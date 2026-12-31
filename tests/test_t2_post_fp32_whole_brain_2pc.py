# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Sprint T2 / Gate T-02 tests: QCPF v1.4.0 Module 22 (4/38 Lean), v2 post-FP32 tiles,
69.03B Marr-Albus 4-claw cerebellum, BF16 MP-2S, Moose lifts, prior-ratio Witness & C0-C6 eval.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from mote import (
    BYTES_PER_CEREBELLAR_CELL,
    COLD_EXTENT_HEADER_BYTES,
    FUNCTIONAL_CONDITIONS,
    GRANULE_4CLAW_PATTERNS,
    HUMAN_CEREBELLUM_NEURONS,
    HUMAN_WHOLE_BRAIN_NEURONS,
    ICOSA_2I_PLANCHEREL_SUM,
    MOTE_ACTIVE_BYTES,
    MOTE_QUIESCENT_BYTES,
    MOTE_V2_ACTIVE_BYTES,
    MOTE_V2_K_ACTIVE_MAX,
    MOTE_V2_QUIESCENT_BYTES,
    MOTES_PER_COLD_EXTENT,
    MOTES_PER_COLD_EXTENT_V2,
    OCTAHEDRAL_2O_CODEBOOK_48,
    PHASE1_TARGET_BRAIN_NEURONS,
    POLAR_EXPRESS_6STEP_COEFFS,
    PYTHAGOREAN_COMMA_DEN,
    PYTHAGOREAN_COMMA_GAP,
    PYTHAGOREAN_COMMA_NUM,
    TILE_FORMAT_V1,
    TILE_FORMAT_V2_POST_FP32,
    WHITE_MATTER_TOTAL_BYTES,
    WHOLE_BRAIN_CEREBELLAR_CELLS,
    DualPCRamConfig,
    MarrAlbus4ClawCerebellum,
    MoteColumnSpec,
    MultiTierSlabPager,
    ToriMind,
    WhiteMatterConnectome64,
    WitnessPriorRatioLedger,
    __version__,
    bf16_philox_stochastic_round,
    bf16_self_correcting_inv_sqrt,
    bf16_stochastic_add_,
    decode_cold_extent_ref,
    encode_cold_extent_ref,
    figure8_moose_energy,
    format_dual_pc_sizing_report,
    hopf_project_s2,
    icosahedral_2i_galois_twin_sweep,
    log_prime_carrier_bank,
    marchenko_pastur_noise_edge,
    moose_covariant_transport,
    moose_gauge_transform_link,
    moose_ring_kk_eigenvalues,
    mp_soft_polar_bf16,
    oct8_spin8_triality_check,
    octahedral_2o_zero_mul_apply,
    octahedral_2o_zero_mul_inverse,
    pack_mote_batch_to_1536b_v2,
    pack_mote_batch_to_4096b_v2,
    philox_2x32_uniform,
    polar_express_bf16,
    pythagorean_comma_lock_metric,
    rank_4claw_tuple,
    raychaudhuri_vorticity_rate,
    run_functional_ablation_suite,
    summarize_ablation_table,
    sym3_character_trace,
    sym3_spin32_readout,
    unrank_4claw_index,
    unpack_mote_batch_from_1536b_v2,
    unpack_mote_batch_from_4096b_v2,
    validate_functional_metric_names,
)
from mote.column_engine import SparseMoteColumnPool, Tier0ControlPlane, default_laminar_nf4_taps_u32
from mote.cuda_kernels import build_and_load_sm86_lib, build_prebuilt_sm86_so
from mote.holon_store import EXTENT_ALIGN_BYTES, CoWMerkleCartridgeStore
from mote.nf4 import AwakePlasticityOverlay

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestT2PostFP32WholeBrain2PC(unittest.TestCase):
    def test_01_lean_4_modules_38_theorems_and_version_lock(self) -> None:
        maj, minor = (int(x) for x in __version__.split(".")[:2])
        self.assertGreaterEqual((maj, minor), (0, 9))
        lock_path = REPO_ROOT / "lean" / "MoteInvariants" / "SPEC_LOCK.json"
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(lock["package"], "MoteInvariants")
        self.assertEqual(lock["lean_version"], "4.14.0")
        self.assertFalse(lock["mathlib"])
        self.assertGreaterEqual(len(lock["files"]), 4)
        self.assertGreaterEqual(sum(len(v) for v in lock["theorems"].values()), 38)
        mod22 = "PostFP32TilesMooseLiftsAndWholeBrain2PC.lean"
        self.assertEqual(len(lock["theorems"][mod22]), 8)

        for fname, expected_sha in lock["files"].items():
            fpath = REPO_ROOT / "lean" / "MoteInvariants" / fname
            raw = fpath.read_bytes()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), expected_sha)
            text = raw.decode("utf-8")
            code_only = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
            code_only = re.sub(r"--.*$", "", code_only, flags=re.MULTILINE)
            self.assertNotRegex(code_only, r"\bsorry\b")
            self.assertNotRegex(code_only, r"\badmit\b")
            self.assertNotRegex(code_only, r"\baxiom\b")
            self.assertNotRegex(code_only, r"\bunsafe\b")
            self.assertNotRegex(code_only, r"@\[extern")
            self.assertNotRegex(code_only, r"@\[implemented_by")

        lake_bin = shutil.which("lake")
        if lake_bin is None:
            cand = Path.home() / ".elan" / "bin" / "lake"
            lake_bin = str(cand) if cand.exists() else None
        if lake_bin is not None:
            proc = subprocess.run(
                [lake_bin, "build"],
                cwd=str(REPO_ROOT / "lean" / "MoteInvariants"),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"lake build failed:\n{proc.stdout}\n{proc.stderr}")

    def test_02_v1_defaults_intact_v2_tile_packing_2mib_exact_and_900b_refs(self) -> None:
        # v1 immutable defaults stay completely intact
        self.assertEqual(MOTE_ACTIVE_BYTES, 8_192)
        self.assertEqual(MOTE_QUIESCENT_BYTES, 2_560)
        self.assertEqual(MOTES_PER_COLD_EXTENT, 819)
        self.assertEqual(WHITE_MATTER_TOTAL_BYTES, 34_816)

        s_v1 = MoteColumnSpec()
        self.assertEqual(s_v1.tile_format, TILE_FORMAT_V1)
        self.assertEqual(s_v1.k_active, 256)
        self.assertTrue(s_v1.fits_l2_budget())

        # v2 Post-FP32 exact byte & GA102 L2 checks
        s_v2 = MoteColumnSpec(tile_format=TILE_FORMAT_V2_POST_FP32)
        self.assertEqual(s_v2.mote_hot_bytes, MOTE_V2_ACTIVE_BYTES)
        self.assertEqual(s_v2.mote_hot_bytes, 4_096)
        self.assertEqual(s_v2.mote_quiescent_bytes, MOTE_V2_QUIESCENT_BYTES)
        self.assertEqual(s_v2.mote_quiescent_bytes, 1_536)
        self.assertEqual(s_v2.k_active, MOTE_V2_K_ACTIVE_MAX)
        self.assertEqual(s_v2.k_active, 512)
        self.assertEqual(s_v2.total_active_l2_bytes, 3_145_728)
        self.assertTrue(s_v2.fits_l2_budget())

        # Exact 2 MiB cold extent packing: 512 + 1365 * 1536 == 2,097,152 B (0 wasted bytes!)
        self.assertEqual(MOTES_PER_COLD_EXTENT_V2, 1_365)
        self.assertEqual(COLD_EXTENT_HEADER_BYTES + 1_365 * 1_536, EXTENT_ALIGN_BYTES)

        # Signed int32 two's-complement cold extent addressing scales past 900B neurons (up to 1,099.5B!)
        target_900b_mote = 3_600_000_000  # 3.6B Motes = 921.6B neurons!
        page_hi = target_900b_mote // MOTES_PER_COLD_EXTENT_V2
        r_hi = target_900b_mote % MOTES_PER_COLD_EXTENT_V2
        enc_hi = encode_cold_extent_ref(page_hi, r_hi, slots_per_extent=MOTES_PER_COLD_EXTENT_V2)
        self.assertTrue(-0x80000000 <= enc_hi <= 0x7FFFFFFF)
        self.assertNotEqual(enc_hi, -1)
        dec_p, dec_r = decode_cold_extent_ref(enc_hi, slots_per_extent=MOTES_PER_COLD_EXTENT_V2)
        self.assertEqual((dec_p, dec_r), (page_hi, r_hi))
        with self.assertRaises(OverflowError):
            encode_cold_extent_ref(0xFFFFFFFF // 1365 + 1, 0, slots_per_extent=1365)
        with self.assertRaises(KeyError):
            decode_cold_extent_ref(-1, slots_per_extent=1365)

        # Bit-exact lossless 24-bit 6xNF4 round-trip in BOTH 1,536 B warm and 4,096 B active v2 tiles
        gen = torch.Generator().manual_seed(2026)
        b_sz = 4
        psi = torch.randn((b_sz, 256, 4), generator=gen) * 0.4
        taps6 = torch.randint(0, 16, (b_sz, 256, 6), generator=gen, dtype=torch.int32)
        packed24 = sum((taps6[:, :, k] << (4 * k)) for k in range(6))
        om = torch.linspace(0.5, 2.0, 256).unsqueeze(0).expand(b_sz, 256).clone()
        scales = torch.full((b_sz, 8), 0.25, dtype=torch.float16)
        wo = torch.full((b_sz,), 0.75, dtype=torch.float16)
        areas = torch.tensor([0, 12, 39, 63], dtype=torch.int32)
        archs = torch.tensor([0, 1, 2, 3], dtype=torch.uint8)
        gens = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
        ahp = torch.tensor([0, 1, 0, 1], dtype=torch.uint8)
        u_moose = torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.bfloat16).expand(b_sz, 4).contiguous()
        f_moose = torch.full((b_sz,), 0.9, dtype=torch.float16)
        two_o = torch.tensor([0, 7, 19, 47], dtype=torch.uint8)

        warm1536 = pack_mote_batch_to_1536b_v2(
            psi_bx256x4=psi,
            scales_bx8_fp16=scales,
            w_out_scale_b_fp16=wo,
            omega_bx256=om,
            area_id_b=areas,
            archetype_b=archs,
            generation_b=gens,
            nf4_taps_bx256_i32=packed24,
            ahp_mask_b=ahp,
            moose_u_bx4_bf16=u_moose,
            moose_f_b_fp16=f_moose,
            two_o_code_b=two_o,
        )
        self.assertEqual(tuple(warm1536.shape), (b_sz, 1_536))
        unp_w = unpack_mote_batch_from_1536b_v2(warm1536)
        self.assertTrue(torch.equal(unp_w["nf4_taps_u32"], packed24))
        self.assertTrue(torch.equal(unp_w["area_id"], areas))
        self.assertTrue(torch.equal(unp_w["archetype"], archs))
        self.assertTrue(torch.equal(unp_w["generation"], gens))
        self.assertTrue(torch.equal(unp_w["ahp_mask"], ahp))
        self.assertTrue(torch.equal(unp_w["two_o_code"], two_o))
        self.assertLess(float((unp_w["omega_256"] - om).abs().max().item()), 0.025)

        act4096 = pack_mote_batch_to_4096b_v2(
            psi_bx256x4_bf16=psi.to(torch.bfloat16),
            nf4_taps_bx256_i32=packed24,
            omega_bx256=om,
            scales_bx8_fp16=scales,
            w_out_scale_b_fp16=wo,
            area_id_b=areas,
            archetype_b=archs,
            generation_b=gens,
            ahp_mask_b=ahp,
            moose_u_bx4_bf16=u_moose,
            moose_f_b_fp16=f_moose,
        )
        self.assertEqual(tuple(act4096.shape), (b_sz, 4_096))
        unp_a = unpack_mote_batch_from_4096b_v2(act4096)
        self.assertTrue(torch.equal(unp_a["nf4_taps_u32"], packed24))
        self.assertTrue(torch.equal(unp_a["psi_bf16"], psi.to(torch.bfloat16)))
        self.assertLess(float((unp_a["omega_256"] - om).abs().max().item()), 0.01)

        # MultiTierSlabPager v2 exact 1,365-slot 2 MiB cold extent flush/prefetch round-trip
        with tempfile.TemporaryDirectory(prefix="mote_v2_pager_") as td:
            store = CoWMerkleCartridgeStore(td)
            pool = SparseMoteColumnPool(n_motes=4, device="cpu", tile_format=TILE_FORMAT_V2_POST_FP32)
            pager = MultiTierSlabPager(
                pool, max_virtual_motes=1_400, warm_ram_capacity_motes=1_400, cold_store=store
            )
            self.assertTrue(pager.is_v2)
            self.assertEqual(pager.quiescent_bytes, 1_536)
            self.assertEqual(pager.motes_per_cold_extent, 1_365)
            pager.allocate_virtual_motes(1_366)
            pager.awake_mode = False
            pages = pager.flush_warm_range_to_cold_sleep(list(range(1_366)))
            self.assertEqual(len(pages), 2)
            self.assertEqual(pager.cold_bytes_written, 2 * EXTENT_ALIGN_BYTES)
            loaded, _ = pager.prefetch_to_vram([0, 1_364, 1_365], current_tick=20)
            self.assertEqual(len(loaded), 3)
            self.assertEqual(pager.residency_summary()["motes_per_cold_extent"], 1_365)
            pool.control_plane.close()

    def test_03_dual_pc_ram_config_17b_and_86b_sizing(self) -> None:
        c_now = DualPCRamConfig.for_existing_2pc()
        r_now = c_now.sizing_report()
        self.assertEqual(r_now["live_capacity_neurons"], 17_179_869_184)
        self.assertGreaterEqual(r_now["live_capacity_neurons"], PHASE1_TARGET_BRAIN_NEURONS)
        self.assertTrue(r_now["fits_phase1_17_08b"])

        c_upg = DualPCRamConfig.for_upgraded_2pc_whole_brain()
        r_upg = c_upg.sizing_report()
        self.assertGreaterEqual(r_upg["live_capacity_neurons"], HUMAN_WHOLE_BRAIN_NEURONS)
        self.assertTrue(r_upg["warm_budget_ok"])
        self.assertTrue(r_upg["fits_whole_brain_86_06b"])
        self.assertIn("whole_86.06B=True", format_dual_pc_sizing_report(c_upg))

    def test_04_sm86_v2_kernel_zero_spills_k512_r64_fma_polish_and_nan_safety(self) -> None:
        # Build prebuilt SM_86 .so if nvcc is installed
        nvcc_bin = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if Path("/usr/local/cuda/bin/nvcc").exists() else None)
        if nvcc_bin is not None:
            so_path, rep = build_prebuilt_sm86_so()
            self.assertTrue(so_path.is_file())
            self.assertTrue(rep.zero_spills, f"SM_86 spills detected: {rep}")
            self.assertLessEqual(rep.max_registers, 64)

        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        # k_active = 512 simultaneous firing Motes (131,072 neurons/tick)
        pool = SparseMoteColumnPool(n_motes=512, device=dev, tile_format=TILE_FORMAT_V2_POST_FP32, max_awake=16)
        self.addCleanup(pool.control_plane.close)
        self.assertEqual(pool.k_active_max, 512)
        ids = torch.arange(512, dtype=torch.int32, device=dev)
        res = pool.step_sparse(
            ids,
            areal_ff=pool.control_plane.areal_cavities[0],
            areal_fb=pool.control_plane.areal_cavities[1],
            steps=2,
            use_cuda_kernel=dev.startswith("cuda"),
        )
        self.assertEqual(tuple(res.phi_mean.shape), (512,))
        self.assertEqual(res.launch_rc, 0)
        self.assertTrue(bool(torch.isfinite(res.phi_mean).all().item()))

        # R = 64 deep BF16 spinor loop: 1-pass FMA Newton polish holds |norm - 1| < 0.015 vs unpolished drift
        gen = torch.Generator().manual_seed(77)
        q0 = torch.randn((256, 4), generator=gen, dtype=torch.float32)
        q0 = (q0 / q0.norm(dim=-1, keepdim=True)).to(torch.bfloat16)

        def _run_r64(polish: bool, use_cuda: bool) -> float:
            p = SparseMoteColumnPool(n_motes=1, device="cuda:0" if use_cuda else "cpu", tile_format=TILE_FORMAT_V2_POST_FP32, max_awake=1)
            try:
                p.psi_pool_bf16[0].copy_(q0.to(p.device))
                p.scales_meta_fp16[0, 9] = 1.6  # non-zero omega rotation
                p.step_sparse(
                    torch.tensor([0], dtype=torch.int32, device=p.device),
                    steps=64,
                    j_scale=0.0,
                    g_bac=0.0,
                    d_base=0.0,
                    gamma_ahp=0.0,
                    phi_max=1.0,
                    step_gain=1.008,
                    polish_enabled=polish,
                    use_cuda_kernel=use_cuda,
                )
                norms = p.psi_pool_bf16[0].float().cpu().norm(dim=-1)
                return float((norms - 1.0).abs().max().item())
            finally:
                p.control_plane.close()

        err_raw_cpu = _run_r64(polish=False, use_cuda=False)
        err_pol_cpu = _run_r64(polish=True, use_cuda=False)
        self.assertGreater(err_raw_cpu, 0.25)
        self.assertLess(err_pol_cpu, 0.015)

        if torch.cuda.is_available():
            err_pol_gpu = _run_r64(polish=True, use_cuda=True)
            self.assertLess(err_pol_gpu, 0.015)
            # NaN / Inf / zero / huge-norm safety on CUDA v2 kernel
            p_nan = SparseMoteColumnPool(n_motes=1, device="cuda:0", tile_format=TILE_FORMAT_V2_POST_FP32, max_awake=1)
            try:
                p_nan.psi_pool_bf16[0].copy_(q0.to("cuda:0"))
                p_nan.psi_pool_bf16[0, 0] = torch.tensor([float("nan"), 0.0, 0.0, 0.0], dtype=torch.bfloat16)
                p_nan.psi_pool_bf16[0, 1] = torch.tensor([float("inf"), 0.0, 0.0, 0.0], dtype=torch.bfloat16)
                p_nan.psi_pool_bf16[0, 2] = torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.bfloat16)
                p_nan.psi_pool_bf16[0, 3] = torch.tensor([50.0, 0.0, 0.0, 0.0], dtype=torch.bfloat16)
                p_nan.step_sparse(
                    torch.tensor([0], dtype=torch.int32, device="cuda:0"),
                    steps=2,
                    d_base=0.0,
                    gamma_ahp=0.0,
                    phi_max=1.0,
                    polish_enabled=True,
                    use_cuda_kernel=True,
                )
                out_psi = p_nan.psi_pool_bf16[0].float().cpu()
                self.assertTrue(bool(torch.isfinite(out_psi).all().item()))
                self.assertTrue(bool((out_psi.norm(dim=-1) > 0.5).all().item()))
            finally:
                p_nan.control_plane.close()

            # Direct CUDA vs PyTorch parity on v2 active tile across all 4 archetypes
            p_c = SparseMoteColumnPool(n_motes=4, device="cuda:0", tile_format=TILE_FORMAT_V2_POST_FP32, max_awake=4)
            p_p = SparseMoteColumnPool(n_motes=4, device="cpu", tile_format=TILE_FORMAT_V2_POST_FP32, max_awake=4)
            try:
                for c in range(4):
                    p_c.col_archetypes[c] = c
                    p_p.col_archetypes[c] = c
                ff = torch.randn((64, 128, 4), generator=gen) * 0.1
                fb = torch.randn((64, 128, 4), generator=gen) * 0.1
                sc = p_c.step_sparse(torch.arange(4, dtype=torch.int32, device="cuda:0"), areal_ff=ff.to("cuda:0"), areal_fb=fb.to("cuda:0"), steps=3, use_cuda_kernel=True)
                sp = p_p.step_sparse(torch.arange(4, dtype=torch.int32), areal_ff=ff, areal_fb=fb, steps=3, use_cuda_kernel=False)
                self.assertLess(float((sc.phi_mean.cpu() - sp.phi_mean).abs().max().item()), 1e-4)
                self.assertTrue(bool(torch.equal(p_c.psi_pool_bf16.cpu(), p_p.psi_pool_bf16)))
            finally:
                p_c.control_plane.close()
                p_p.control_plane.close()

    def test_05_marr_albus_4claw_cerebellum(self) -> None:
        self.assertEqual(GRANULE_4CLAW_PATTERNS, 635_376)
        self.assertEqual(BYTES_PER_CEREBELLAR_CELL, 2)
        audit_50m = MarrAlbus4ClawCerebellum.scaling_audit(50_000_000)
        self.assertEqual(audit_50m["mossy_weight_bytes"], 0)
        self.assertAlmostEqual(float(audit_50m["cell_storage_gb"]), 0.1, places=6)
        audit_69b = MarrAlbus4ClawCerebellum.scaling_audit(WHOLE_BRAIN_CEREBELLAR_CELLS)
        self.assertAlmostEqual(float(audit_69b["cell_storage_gb"]), 138.06, places=2)
        self.assertTrue(bool(audit_69b["fits_upgraded_pc2"]))

        # Exact combinadic bijection spot-checks + vectorized batch round-trip
        sample_idx = torch.tensor([0, 1, 1000, 123_456, 500_000, GRANULE_4CLAW_PATTERNS - 1], dtype=torch.int64)
        claws = unrank_4claw_index(sample_idx)
        self.assertTrue(torch.equal(rank_4claw_tuple(claws), sample_idx))
        for i in (0, 42, 635_375):
            tup = unrank_4claw_index(i).tolist()
            self.assertEqual(rank_4claw_tuple(tup), i)
        with self.assertRaises(ValueError):
            rank_4claw_tuple([3, 3, 4, 5])
        with self.assertRaises(IndexError):
            unrank_4claw_index(GRANULE_4CLAW_PATTERNS)

        cb = MarrAlbus4ClawCerebellum(n_cells=8_192, n_outputs=16)
        self.assertEqual(cb.mossy_weight_bytes, 0)
        self.assertEqual(cb.storage_bytes, 8_192 * 2)
        mf = torch.randn((64,), generator=torch.Generator().manual_seed(9))
        out = cb.forward_sparse(mf, top_m=8)
        self.assertEqual(int(out["active_granule_ids"].numel()), math.comb(8, 4))
        self.assertTrue(bool(torch.isfinite(out["dentate_out"]).all().item()))
        before = cb.cell_nf4_u8.clone()
        mag = cb.adapt_climbing_error(
            out["active_granule_ids"],
            out["granule_activity"],
            torch.ones((16,)) * 0.8,
            lr=0.4,
        )
        self.assertGreater(mag, 0.0)
        self.assertFalse(bool(torch.equal(cb.cell_nf4_u8, before)))

    def test_06_bf16_residual_inv_sqrt_polar_express_mp_and_philox_sr(self) -> None:
        gen = torch.Generator().manual_seed(20261230)
        d = 16
        eig_vals = torch.linspace(1.0, 25.0, d, dtype=torch.float64)
        u_q, _ = torch.linalg.qr(torch.randn((d, d), generator=gen, dtype=torch.float64))
        a_spd = u_q @ torch.diag(eig_vals) @ u_q.T
        ref = u_q @ torch.diag(eig_vals.rsqrt()) @ u_q.T
        for n_steps in (4, 6, 8):
            est = bf16_self_correcting_inv_sqrt(a_spd, steps=n_steps).double()
            rel = float((est - ref).norm() / ref.norm())
            self.assertLess(rel, 0.03, msg=f"BF16 inv-sqrt failed at steps={n_steps}: rel={rel}")

        self.assertEqual(len(POLAR_EXPRESS_6STEP_COEFFS), 6)
        rect = torch.randn((32, 16), generator=gen)
        pe = polar_express_bf16(rect)
        self.assertEqual(pe.dtype, torch.bfloat16)
        sv_pe = torch.linalg.svdvals(pe.float())
        self.assertGreater(float(sv_pe.min().item()), 0.90)
        self.assertLess(float(sv_pe.max().item()), 1.05)

        # MP soft-polar keeps signal singular values high while suppressing sub-MP noise
        u_sig, _ = torch.linalg.qr(torch.randn((64, 16), generator=gen))
        noise = torch.randn((64, 16), generator=gen) * 0.25
        sig_m = 5.0 * (u_sig[:, :2] @ torch.eye(2, 16))
        edge = marchenko_pastur_noise_edge(64, 16, 0.25)
        self.assertAlmostEqual(edge, 0.25 * (1.0 + math.sqrt(16 / 64)), places=6)
        mp_out = mp_soft_polar_bf16(sig_m + noise, noise_std=0.25)
        sv_mp = torch.linalg.svdvals(mp_out.float())
        self.assertGreater(float(sv_mp[0].item()), float(sv_mp[-1].item()) * 1.4)

        # Stateless Philox 2x32 unbiased SR across positive, negative, zero, and power-of-2 boundaries
        u0 = philox_2x32_uniform((1000,), step_seed=11)
        u1 = philox_2x32_uniform((1000,), step_seed=11)
        self.assertTrue(torch.equal(u0, u1))
        for base_val, delta in ((1.0, 1.0e-4), (-1.0, -1.0e-4), (0.0, 1.0e-6), (2.0, -2.0e-4)):
            target = base_val + delta
            x_t = torch.full((20_000,), target, dtype=torch.float32)
            sr = bf16_philox_stochastic_round(x_t, step_seed=123).float()
            tol = max(abs(base_val), 1.0) * 4.5e-4
            self.assertLess(abs(float(sr.mean().item()) - target), tol)
        w_bf = torch.ones((10_000,), dtype=torch.bfloat16)
        bf16_stochastic_add_(w_bf, torch.full((10_000,), 1.0e-4), step_seed=99)
        self.assertLess(abs(float(w_bf.float().mean().item()) - 1.0001), 4.5e-4)

        ov = AwakePlasticityOverlay(max_awake=4, device="cpu")
        ov.three_factor_step(
            torch.tensor([0], dtype=torch.int32),
            torch.full((1, 256, 6), 0.01),
            1.0,
            stochastic_round_bf16=True,
            sr_seed=7,
        )
        self.assertGreater(float(ov.delta_w_bf16[0].float().abs().sum().item()), 0.0)

    def test_07_sym3_2o_2i_moose_log_prime_raychaudhuri_and_spin8_triality(self) -> None:
        q = torch.tensor([0.6, -0.5, 0.4, 0.47958315233127197], dtype=torch.float64)
        self.assertLess(float((hopf_project_s2(-q) - hopf_project_s2(q)).abs().max().item()), 1e-13)
        self.assertLess(float((sym3_spin32_readout(-q) + sym3_spin32_readout(q)).abs().max().item()), 1e-13)
        self.assertLess(abs(float((sym3_character_trace(-q) + sym3_character_trace(q)).item())), 1e-13)

        self.assertEqual(len(OCTAHEDRAL_2O_CODEBOOK_48), 48)
        v4 = torch.tensor([1.5, -2.25, 0.75, -3.0], dtype=torch.float64)
        for cid in range(48):
            w4 = octahedral_2o_zero_mul_apply(v4, cid)
            self.assertEqual(float((w4 * w4).sum().item()), float((v4 * v4).sum().item()))
            self.assertTrue(torch.equal(octahedral_2o_zero_mul_inverse(w4, cid), v4))

        self.assertEqual(ICOSA_2I_PLANCHEREL_SUM, 120)
        g2i = icosahedral_2i_galois_twin_sweep(q, a_coeff=3.0, b_coeff=2.0)
        self.assertLess(abs(float(g2i["trace_sum"]) - 6.0), 1e-13)
        self.assertLess(abs(float(g2i["tensor_trace"]) - (9.0 - 20.0)), 1e-13)
        self.assertLess(float(g2i["phi_sum_err"]), 1e-14)
        self.assertLess(float(g2i["phi_prod_err"]), 1e-14)

        # Figure-8 SU(2) Moose link gauge covariance & KK dispersion
        conn = WhiteMatterConnectome64(device="cpu")
        self.assertEqual(conn.nbytes, 34_816)
        self.assertEqual(conn.moose_link_bytes(), 64 * 64 * 8)
        g1 = torch.tensor([0.8, 0.2, -0.4, 0.4], dtype=torch.float64)
        g1 = g1 / g1.norm()
        g2 = torch.tensor([0.7, -0.3, 0.5, 0.4], dtype=torch.float64)
        g2 = g2 / g2.norm()
        u12 = torch.tensor([0.6, 0.4, -0.3, 0.6244997998398398], dtype=torch.float64)
        u12 = u12 / u12.norm()
        qa = torch.tensor([0.5, -0.5, 0.5, 0.5], dtype=torch.float64)
        qb = torch.tensor([0.3, 0.4, -0.5, 0.7071067811865476], dtype=torch.float64)
        u_prime = moose_gauge_transform_link(g1, u12, g2)
        lhs = float((moose_covariant_transport(g1, qa) * moose_covariant_transport(u_prime, moose_covariant_transport(g2, qb))).sum().item())
        rhs = float((qa * moose_covariant_transport(u12, qb)).sum().item())
        self.assertLess(abs(lhs - rhs), 1e-13)
        z = torch.zeros((4,), dtype=torch.float64)
        self.assertEqual(figure8_moose_energy(0.0, z, qa, qb, qa, qb), 0.0)
        self.assertEqual(figure8_moose_energy(1.5, qa, qa, qa, qa, qa), 0.0)
        self.assertGreater(figure8_moose_energy(1.5, z, qa, qa, qb, qb), 0.0)
        kk = moose_ring_kk_eigenvalues(8)
        expected_kk = torch.tensor(sorted(4.0 * math.sin(math.pi * k / 8) ** 2 for k in range(8)), dtype=torch.float64)
        self.assertLess(float((kk - expected_kk).abs().max().item()), 1e-12)

        # Log-prime carrier bank, Pythagorean comma, Raychaudhuri & Spin(8) triality
        bank = log_prime_carrier_bank(64)
        self.assertEqual(tuple(bank.shape), (64,))
        self.assertTrue(bool((bank[1:] > bank[:-1]).all().item()))
        self.assertEqual(PYTHAGOREAN_COMMA_NUM - PYTHAGOREAN_COMMA_DEN, PYTHAGOREAN_COMMA_GAP)
        self.assertEqual(PYTHAGOREAN_COMMA_GAP, 7_153)
        cm = pythagorean_comma_lock_metric()
        self.assertEqual(cm["exact_comma_match"], 1.0)
        self.assertLess(raychaudhuri_vorticity_rate(0.5, 0.4, 0.0), 0.0)
        self.assertGreater(raychaudhuri_vorticity_rate(0.5, 0.4, 1.2), 0.0)
        gen = torch.Generator().manual_seed(55)
        ox = torch.randn((32, 8), generator=gen, dtype=torch.float64)
        oy = torch.randn((32, 8), generator=gen, dtype=torch.float64)
        oz = torch.randn((32, 8), generator=gen, dtype=torch.float64)
        self.assertTrue(bool(oct8_spin8_triality_check(ox, oy, oz)["healthy"]))

    def test_08_witness_prior_ratio_identifiability_and_c0_c6_functional_eval(self) -> None:
        # Prior-ratio ledger preserves pre-tick log_p_t separately from post-sensory log_q_t
        ledger = WitnessPriorRatioLedger(n_channels=8)
        lp1 = ledger.snapshot_pre_tick_prior(1)
        ev1 = torch.tensor([3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        e1 = ledger.record_posterior(1, ev1, ema_habit=0.5)
        self.assertTrue(torch.equal(e1.log_p_baseline, lp1))
        self.assertTrue(torch.allclose(e1.log_q_posterior - e1.log_p_baseline, e1.sensory_log_ratio, atol=1e-6))
        # Reset prevents baseline leakage across episodes/contexts
        ledger.reset_context()
        self.assertEqual(len(ledger.history), 0)
        lp_fresh = ledger.snapshot_pre_tick_prior(1)
        self.assertTrue(torch.allclose(lp_fresh, lp1, atol=1e-7))

        # Live ToriMind populates Witness fields without error
        tori = ToriMind(pool_capacity_motes=256, device="cpu")
        self.addCleanup(tori.close)
        r1 = tori.step_awake_tick(aec_mic_pcm=None, camera_rgb=None)
        self.assertLess(r1.witness_log_prior_baseline, 0.0)
        self.assertGreaterEqual(r1.witness_sensory_log_ratio, 0.0)
        self.assertGreaterEqual(r1.witness_kl_surprise, 0.0)
        self.assertEqual(len(tori.witness_ledger.history), 1)

        # C0-C6 non-consciousness functional ablation harness & metric-name hygiene guard
        self.assertEqual(len(FUNCTIONAL_CONDITIONS), 7)
        with self.assertRaises(ValueError):
            validate_functional_metric_names(["mean_consciousness_score"])
        with self.assertRaises(ValueError):
            validate_functional_metric_names(["qualia_index"])
        results = run_functional_ablation_suite(n_ticks=3, pool_capacity_motes=256, device="cpu")
        self.assertEqual(set(results.keys()), set(FUNCTIONAL_CONDITIONS))
        self.assertEqual(results["C6_PRIOR_OVERWRITE_ABLATION"].metrics["prior_identifiable_fraction"], 0.0)
        self.assertEqual(results["C0_INTACT_SUSTAINED"].metrics["prior_identifiable_fraction"], 1.0)
        self.assertEqual(results["C3_KZ_ZERO_SHEET_UNCOUPLED"].metrics["mean_kz_intersheet_delta"], 0.0)
        self.assertEqual(results["C4_HOPF_S2_PHASE_ERASED"].metrics["mean_z2_scalar_channel"], 0.0)
        table = summarize_ablation_table(results)
        self.assertIn("C0_INTACT_SUSTAINED", table)
        self.assertIn("C6_PRIOR_OVERWRITE_ABLATION", table)

    def test_09_v08_tripwire_file_untouched(self) -> None:
        # Shallow-clone-safe exact SHA-256 lock on tests/test_v08_five_fixes.py (matches tag v0.8.0)
        expected_sha = "6db094b0e8f5d4bbf41fe208e14c623e05f4535606a2e7861af42c1da3f22ab2"
        fpath = REPO_ROOT / "tests" / "test_v08_five_fixes.py"
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        self.assertEqual(actual_sha, expected_sha, "tests/test_v08_five_fixes.py SHA-256 mismatch vs v0.8.0!")
        has_tag = subprocess.run(
            ["git", "rev-parse", "--verify", "v0.8.0"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if has_tag.returncode == 0:
            proc = subprocess.run(
                ["git", "diff", "v0.8.0", "--", "tests/test_v08_five_fixes.py"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(proc.stdout, "", "tests/test_v08_five_fixes.py MUST remain 0-byte diff vs v0.8.0!")

    def test_10_stage4_red_team_regressions(self) -> None:
        # 1. v2 pool has ZERO dead FP32 omega_pool & BF16-encoded Moose identity (0x3F80 = 1.0)
        pool = SparseMoteColumnPool(n_motes=4, device="cpu", tile_format=TILE_FORMAT_V2_POST_FP32, max_awake=4)
        self.assertIsNone(pool.omega_pool)
        self.assertEqual(float(pool.scales_meta_fp16[0, 12:16].view(torch.bfloat16)[0].item()), 1.0)
        custom_om = torch.linspace(0.6, 1.8, 256)
        pool.encode_v2_omega(0, custom_om)
        self.assertLess(float((pool.decode_v2_omega(0) - custom_om).abs().max().item()), 0.01)

        # 2. consolidate_slot_to_nf4 preserves v2 d_omega high byte (bits 24..31)
        ov = AwakePlasticityOverlay(max_awake=4, device="cpu")
        ov.delta_w_bf16[0].fill_(0.05)
        hi_before = (pool.nf4_domega_u32[0] >> 24) & 0xFF
        ov.consolidate_slot_to_nf4(0, 0, pool.nf4_domega_u32, pool.scales_fp16, preserve_high_byte=True)
        hi_after = (pool.nf4_domega_u32[0] >> 24) & 0xFF
        self.assertTrue(torch.equal(hi_before, hi_after))
        pool.control_plane.close()

        # 3. v2 pager exclusive 1-for-1 swap preserves d_omega, moose_u, moose_f & blocks cold fmt mismatch
        with tempfile.TemporaryDirectory(prefix="mote_rt_swap_") as td:
            store = CoWMerkleCartridgeStore(td)
            p_v2 = SparseMoteColumnPool(n_motes=2, device="cpu", tile_format=TILE_FORMAT_V2_POST_FP32, max_awake=2)
            pager = MultiTierSlabPager(p_v2, max_virtual_motes=4, warm_ram_capacity_motes=2, cold_store=store)
            p_v2.encode_v2_omega(0, custom_om)
            p_v2.scales_meta_fp16[0, 12:16].view(torch.bfloat16).copy_(torch.tensor([0.6, 0.8, 0.0, 0.0], dtype=torch.bfloat16))
            p_v2.scales_meta_fp16[0, 16] = torch.tensor(0.42, dtype=torch.float16)
            pager.bind_existing_resident_columns([0, 1], current_tick=0)
            pager.allocate_virtual_motes(2)
            # Evict/swap gid=0 <-> gid=2 on a 100%-full warm slab without losing gid=2 or omega/moose!
            loaded, _ = pager.prefetch_to_vram([2], current_tick=20)
            self.assertEqual(len(loaded), 1)
            loaded0, _ = pager.prefetch_to_vram([0], current_tick=40)
            self.assertEqual(len(loaded0), 1)
            slot0 = loaded0[0]
            self.assertLess(float((p_v2.decode_v2_omega(slot0) - custom_om).abs().max().item()), 0.04)
            self.assertAlmostEqual(float(p_v2.scales_meta_fp16[slot0, 16].item()), 0.42, places=2)
            # Mismatched tile_format MUST raise ValueError
            with self.assertRaises(ValueError):
                MultiTierSlabPager(p_v2, max_virtual_motes=4, warm_ram_capacity_motes=2, tile_format=TILE_FORMAT_V1)
            p_v2.control_plane.close()

        # 4. Polar Express BF16 cushion eliminates kappa=1000 blowups
        gen = torch.Generator().manual_seed(123)
        for _ in range(10):
            u, _ = torch.linalg.qr(torch.randn((32, 16), generator=gen))
            v, _ = torch.linalg.qr(torch.randn((16, 16), generator=gen))
            svs = torch.logspace(-3.0, 0.0, 16)
            pe_out = polar_express_bf16(u @ torch.diag(svs) @ v.T)
            self.assertTrue(bool(torch.isfinite(pe_out).all().item()))
            self.assertLess(float(torch.linalg.svdvals(pe_out.float()).max().item()), 1.2)

        # 5. bf16_self_correcting_inv_sqrt handles extreme scales & kappa=1500 without NaN/Inf/0
        u16, _ = torch.linalg.qr(torch.randn((16, 16), generator=gen, dtype=torch.float64))
        a_hi_k = u16 @ torch.diag(torch.linspace(1.0, 1500.0, 16, dtype=torch.float64)) @ u16.T
        inv_hi = bf16_self_correcting_inv_sqrt(a_hi_k, steps=8)
        self.assertTrue(bool(torch.isfinite(inv_hi).all().item()))
        self.assertLess(float(inv_hi.norm().item()), 10.0)
        self.assertTrue(bool(torch.isfinite(bf16_self_correcting_inv_sqrt(5e-12 * torch.eye(4))).all().item()))
        self.assertGreater(float(bf16_self_correcting_inv_sqrt(1e10 * torch.eye(4)).norm().item()), 0.0)

        # 6. Philox SR subnormal unbiasedness & overflow safety
        x_sub = torch.full((40_000,), 5e-41, dtype=torch.float32)
        sr_sub = bf16_philox_stochastic_round(x_sub, step_seed=7).float()
        self.assertGreater(float(sr_sub.mean().item()), 2.5e-41)
        self.assertLess(float(sr_sub.mean().item()), 8.0e-41)
        self.assertTrue(bool(torch.isfinite(bf16_philox_stochastic_round(torch.tensor([-3.402e38, 3.402e38]))).all().item()))

        # 7. True 48-element transitive GL_2(F_3) 2O codebook containing monStep (-x, w, -z, y)
        self.assertEqual(len(OCTAHEDRAL_2O_CODEBOOK_48), 48)
        self.assertEqual(len({e[0][0] for e in OCTAHEDRAL_2O_CODEBOOK_48}), 4)
        self.assertIn(((1, 0, 3, 2), (-1, 1, -1, 1)), OCTAHEDRAL_2O_CODEBOOK_48)

        # 8. Algebraic icosian 2I Galois twin sweep applies real non-zero rotation w/ exact sqrt(5) cancel
        q_in = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
        g2 = icosahedral_2i_galois_twin_sweep(q_in)
        self.assertTrue(torch.allclose(g2["recombined"], torch.tensor([0.5, 0.25, -0.25, 0.0], dtype=torch.float64), atol=1e-14))

        # 9. Connectome fb_delayed Moose gauge covariance & post-init tract preservation
        conn = WhiteMatterConnectome64(device="cpu")
        conn.w_tract_fp16[40, 5] = 0.5
        conn.myelin_gain_fp16[40, 5] = 1.0
        conn.delay_ticks_u8[40, 5] = 1
        conn.structural_mask_bool[40, 5] = True
        conn.set_moose_link(2, 1, torch.tensor([0.6, 0.8, 0.0, 0.0]))
        ff0 = torch.zeros((64, 4))
        ff0[5] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        conn.reset_delay_rings()
        conn.step_delay_ring(ff0, ff0)
        out_ff, out_fb = conn.step_delay_ring(torch.zeros_like(ff0), torch.zeros_like(ff0))
        # Area 40 (high hierarchy) <- Area 5 (low hierarchy) has SLN ~ 0.964, so (1-SLN) * 0.85 * 0.5 ~ 0.015.
        self.assertGreater(float(out_ff[40].norm().item()), 0.05)
        self.assertGreater(float(out_fb[40].norm().item()), 0.01)

        # 10. Cerebellum 4-claw neighbor preservation & FP16 overflow clamp + cell_offset reachability
        cb = MarrAlbus4ClawCerebellum(n_cells=8_192, n_outputs=16)
        # Cell 0 sits in zone 0; update only cell 100 with a huge error to grow zone 0 scale.
        before_c0 = float(cb._unpack_cells(torch.tensor([0]))[0].item())
        cb.adapt_climbing_error(
            torch.tensor([100]),
            torch.tensor([10.0]),
            torch.full((16,), 10.0),
            lr=10.0,
        )
        after_c0 = float(cb._unpack_cells(torch.tensor([0]))[0].item())
        self.assertLess(abs(after_c0 - before_c0), 0.15)
        # Huge error never produces NaN/Inf FP16 zone scale
        cb.adapt_climbing_error(
            torch.tensor([100]),
            torch.tensor([1e6]),
            torch.full((16,), 1e6),
            lr=1e6,
        )
        self.assertTrue(bool(torch.isfinite(cb.zone_scales_fp16).all().item()))
        self.assertTrue(bool(torch.isfinite(cb.forward_sparse(torch.ones((64,)))["dentate_out"]).all().item()))

        # 11. WitnessPriorRatioLedger rejects unpaired/duplicate calls and handles -Inf logits cleanly
        led = WitnessPriorRatioLedger(n_channels=4)
        with self.assertRaises(RuntimeError):
            led.record_posterior(1, torch.zeros((4,)))
        led.snapshot_pre_tick_prior(1)
        with self.assertRaises(RuntimeError):
            led.snapshot_pre_tick_prior(2)
        e_inf = led.record_posterior(1, torch.tensor([1.0, float("-inf"), 0.0, 0.0]))
        self.assertTrue(math.isfinite(e_inf.kl_surprise))
        self.assertGreater(e_inf.kl_surprise, 0.0)

        # 12. Real C3/C4/C6 ablations produce genuinely distinct dynamics vs C0
        ab = run_functional_ablation_suite(n_ticks=4, pool_capacity_motes=256, device="cpu")
        self.assertNotEqual(
            ab["C3_KZ_ZERO_SHEET_UNCOUPLED"].metrics["mean_l23_energy"],
            ab["C0_INTACT_SUSTAINED"].metrics["mean_l23_energy"],
        )
        self.assertNotEqual(
            ab["C4_HOPF_S2_PHASE_ERASED"].metrics["mean_l23_energy"],
            ab["C0_INTACT_SUSTAINED"].metrics["mean_l23_energy"],
        )
        self.assertEqual(ab["C6_PRIOR_OVERWRITE_ABLATION"].metrics["mean_abs_log_ratio_surprise"], 0.0)
        self.assertEqual(ab["C6_PRIOR_OVERWRITE_ABLATION"].metrics["prior_identifiable_fraction"], 0.0)
        self.assertGreater(ab["C0_INTACT_SUSTAINED"].metrics["mean_abs_log_ratio_surprise"], 0.0)

        # 13. v2_post_fp32 ToriMind runs tick%4==0 growth path & round-trips BrainCheckpointManager
        from mote.brain_checkpoint import BrainCheckpointManager
        from mote.column_spec import ToriSeedConfig

        cfg_v2 = ToriSeedConfig(column_spec=MoteColumnSpec(tile_format=TILE_FORMAT_V2_POST_FP32))
        with tempfile.TemporaryDirectory(prefix="mote_rt_v2_ckpt_") as td:
            t_v2 = ToriMind(cfg=cfg_v2, pool_capacity_motes=128, device="cpu")
            try:
                t_v2.assign_canonical_64_areas()
                self.assertTrue(bool(getattr(t_v2.pool, "is_v2", False)))
                for _ in range(4):
                    t_v2.step_awake_tick(aec_mic_pcm=None, camera_rgb=None)
                cm = BrainCheckpointManager(td)
                cm.save_checkpoint(t_v2)
                snap_psi = t_v2.pool.psi_pool_bf16.clone()
                snap_taps = t_v2.pool.nf4_domega_u32.clone()
                snap_meta = t_v2.pool.scales_meta_fp16.clone()
                t_v2.pool.psi_pool_bf16.zero_()
                t_v2.pool.nf4_domega_u32.zero_()
                t_v2.pool.scales_meta_fp16.zero_()
                cm.load_latest_checkpoint(t_v2)
                self.assertTrue(torch.equal(t_v2.pool.psi_pool_bf16, snap_psi))
                self.assertTrue(torch.equal(t_v2.pool.nf4_domega_u32, snap_taps))
                self.assertTrue(torch.equal(t_v2.pool.scales_meta_fp16, snap_meta))
            finally:
                t_v2.close()


if __name__ == "__main__":
    unittest.main()
