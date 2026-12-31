# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Mote v1.1.0 (Whole-Brain Substrate 1.1 — Pre-Launch Tori Booster) & QCPF v2.1.0 tests.

Covers Modules 25-26 (`8` Lean modules / `64` zero-Mathlib theorems), device-native Half-Address
Split `27+27` & `7`-midpoint `v3` codecs (bit-exact `v1.0.0 <-> v1.1.0` parity & speedup),
offset-balanced unsigned `{0,1,2}` zero-carry ternary MAC + `16,384`-MAC `INT32` `L1` guard,
`Start-Frozen` regulated-adapter parity guard, `Wit-Product` `<=36`-slice streaming verify fold,
bilateral `S^4` Quaternionic Hopf + `MinCyc S^4` + `Real-Branch` + `A-Positive` + `84`-node
`Delta_5` `Claustrum_GNW` (`area_id=43`) cubature, feedback-safe `N = deg + 2*wt` ZPD rank,
division-free Fermat-`65537` CSR jet-ring, `24`-bucket Clifford grade-phase sandwich, Koszul
Jacobi defect, and base-`2^32` packed modular right-inverse rank certificate.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import struct
import subprocess
import time
import unittest
from pathlib import Path

import torch

from mote import (
    CLAUSTRUM_GNW_AREA_ID,
    CLIFFORD_GRADE_PHASE_BUCKETS,
    FERMAT_PRIME_65537,
    INT32_L1_SAFE_MAX_TERNARY_MACS,
    MOTE_V3_QUIESCENT_BYTES,
    MOTES_PER_COLD_EXTENT_V3,
    NF3_LUT8_LIST,
    NF3_MIDPOINTS_7,
    NF4_MIDPOINTS_15,
    SIMPLEX_DELTA5_CUBATURE_NODE_COUNT,
    TILE_FORMAT_V3_GENOMIC_TERNARY,
    WIT_PRODUCT_MAX_SLICE,
    Fermat65537CSRJetRing,
    MultiTierSlabPager,
    Phase1BilateralClusterRunner,
    Phase1ClusterConfig,
    RightHemisphereCompanionService,
    StartFrozenRegulatedAdapterGuard,
    ToriMind,
    ZPDFeedbackRankError,
    __version__,
    apply_regulated_adapter_counterterm,
    augmentation_ideal_vacuum_guard,
    build_packed_modular_right_inverse_certificate,
    check_16384_mac_int32_l1_guard,
    claustrum_gnw_s4_cubature_consolidate,
    clifford_24bucket_grade_phase_sandwich,
    compute_feedback_termination_rank,
    fermat_65537_reduce,
    format_five_rung_report,
    genomic_w_dna_prior,
    half_address_xor_parity_recover,
    heisenberg_bilateral_order_commutator,
    integrate_simplex_delta5_degree7,
    koszul_quat_jacobi_defect,
    nf3_lut8_tensor,
    nf4_lut16_tensor,
    offset_balanced_unsigned_ternary_mac,
    pack_base3_6tap_10bit,
    pack_mote_batch_to_768b_v3,
    pack_spinors_nf3_384b,
    philox_2x32_uniform,
    poincare_mincyc_s4_loop,
    quaternionic_hopf_s4_bilateral_readout,
    real_branch_transport_consolidate,
    run_five_rung_scale_benchmark,
    simplex_delta5_84_nodes_and_weights,
    unpack_base3_6tap_10bit,
    unpack_mote_batch_from_768b_v3,
    unpack_spinors_nf3_384b,
    validate_feedback_safe_weighted_rank,
    verify_packed_modular_right_inverse_certificate,
    wit_product_streaming_verify_fold,
)
from mote.column_engine import SparseMoteColumnPool
from mote.holon_store import EXTENT_ALIGN_BYTES
from mote.nf4 import _BASE_LAMINAR_TAPS_CPU, NF4_LUT16_LIST
from mote.slab_pager import COLD_EXTENT_HEADER_BYTES

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestV11I8CQTSBooster(unittest.TestCase):
    def test_01_lean_8_modules_64_theorems_version_and_attribution(self) -> None:
        self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:3]), (1, 1, 0))
        lock = json.loads((REPO_ROOT / "lean" / "MoteInvariants" / "SPEC_LOCK.json").read_text(encoding="utf-8"))
        self.assertEqual(lock["lean_version"], "4.14.0")
        self.assertFalse(lock["mathlib"])
        self.assertGreaterEqual(len(lock["files"]), 8)
        self.assertGreaterEqual(sum(len(v) for v in lock["theorems"].values()), 64)
        self.assertEqual(len(lock["theorems"]["HalfAddressZeroCarryAndPlasticitySafety.lean"]), 8)
        self.assertEqual(len(lock["theorems"]["QuaternionicHopfMinCycAndFermatJetRing.lean"]), 4)

        for fname, sha_exp in lock["files"].items():
            fpath = REPO_ROOT / "lean" / "MoteInvariants" / fname
            self.assertEqual(hashlib.sha256(fpath.read_bytes()).hexdigest(), sha_exp)
            txt = fpath.read_text(encoding="utf-8")
            code_only = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
            code_only = re.sub(r"--.*$", "", code_only, flags=re.MULTILINE)
            for bad in (r"\bsorry\b", r"\badmit\b", r"\baxiom\b", r"\bunsafe\b"):
                self.assertNotRegex(code_only, bad)
            self.assertIn("namespace Mote", txt)
            self.assertNotIn("namespace QCPF.", txt)

        for doc in ("README.md", "NOTICE", "ARCHITECTURE_MASTER_PLAN.md"):
            dtxt = (REPO_ROOT / doc).read_text(encoding="utf-8")
            self.assertIn("@cirnosad", dtxt)
            self.assertIn("@MpoukasNikos", dtxt)
        notice_txt = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
        self.assertIn("SchreiberUrs/I8-project", notice_txt)
        self.assertIn("arXiv:2601.03150v2", notice_txt)

        proc = subprocess.run(
            ["git", "diff", "v0.7.5-fixes", "--", "tests/test_v08_five_fixes.py"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, "")

    def test_02_bit_exact_v3_codec_parity_and_half_address_speedup(self) -> None:
        # Wire layout lock: 320 + 384 + 64 = 768 B, 2,730 Motes + 512 B header = 2 MiB exact
        self.assertEqual(MOTE_V3_QUIESCENT_BYTES, 768)
        self.assertEqual(MOTES_PER_COLD_EXTENT_V3, 2_730)
        self.assertEqual(COLD_EXTENT_HEADER_BYTES + MOTES_PER_COLD_EXTENT_V3 * MOTE_V3_QUIESCENT_BYTES, EXTENT_ALIGN_BYTES)

        # 1. Exhaustive parity over all 729 base-3 6-tap codes (legacy // pows % 3 vs 27+27 split LUT)
        codes = torch.arange(729, dtype=torch.int64)
        pows6 = torch.tensor([1, 3, 9, 27, 81, 243], dtype=torch.int64)
        ref_taps = (((codes.unsqueeze(-1) // pows6) % 3) - 1).to(torch.int8)
        # Pad 729 -> 768 = 3 * 256
        pad = torch.zeros((39, 6), dtype=torch.int8)
        taps_3 = torch.cat((ref_taps, pad), dim=0).reshape(3, 256, 6)
        packed_3 = pack_base3_6tap_10bit(taps_3)
        self.assertEqual(tuple(packed_3.shape), (3, 320))
        # Verify exact legacy byte packing against our Half-Address pack
        c_ref = (((taps_3.to(torch.int64) + 1) * pows6.view(1, 1, 6)).sum(dim=-1)).view(3, 64, 4)
        ref_bytes = torch.empty((3, 320), dtype=torch.uint8)
        ref_bytes[:, 0::5] = (c_ref[:, :, 0] & 0xFF).to(torch.uint8)
        ref_bytes[:, 1::5] = (((c_ref[:, :, 0] >> 8) & 0x03) | ((c_ref[:, :, 1] & 0x3F) << 2)).to(torch.uint8)
        ref_bytes[:, 2::5] = (((c_ref[:, :, 1] >> 6) & 0x0F) | ((c_ref[:, :, 2] & 0x0F) << 4)).to(torch.uint8)
        ref_bytes[:, 3::5] = (((c_ref[:, :, 2] >> 4) & 0x3F) | ((c_ref[:, :, 3] & 0x03) << 6)).to(torch.uint8)
        ref_bytes[:, 4::5] = ((c_ref[:, :, 3] >> 2) & 0xFF).to(torch.uint8)
        self.assertTrue(torch.equal(packed_3, ref_bytes))
        self.assertTrue(torch.equal(unpack_base3_6tap_10bit(packed_3), taps_3))

        # Invalid code >= 729 and out-of-range ternary values rejected
        bad_code = torch.full((1, 320), 0xFF, dtype=torch.uint8)
        with self.assertRaises(ValueError):
            unpack_base3_6tap_10bit(bad_code)
        bad_tern = torch.zeros((1, 256, 6), dtype=torch.int8)
        bad_tern[0, 0, 0] = 2
        with self.assertRaises(ValueError):
            pack_base3_6tap_10bit(bad_tern)

        # 2. ULP-exact NF3 (7-compare) & NF4 (15-threshold bucketize) parity vs argmin
        def _f_to_ord(f: float) -> int:
            u = struct.unpack("<I", struct.pack("<f", f))[0]
            return (~u & 0xFFFFFFFF) if (u & 0x80000000) else (u | 0x80000000)

        def _ord_to_f(o: int) -> float:
            u = (o & 0x7FFFFFFF) if (o & 0x80000000) else (~o & 0xFFFFFFFF)
            return struct.unpack("<f", struct.pack("<I", u))[0]

        edges = []
        for v in list(NF3_MIDPOINTS_7) + list(NF4_MIDPOINTS_15) + list(NF3_LUT8_LIST) + list(NF4_LUT16_LIST) + [0.0]:
            ov = _f_to_ord(float(v))
            for d in range(-4, 5):
                edges.append(_ord_to_f(ov + d))
        x_probe = torch.cat((torch.linspace(-1.0, 1.0, 200_001), torch.tensor(edges).clamp(-1.0, 1.0)))
        lut3 = nf3_lut8_tensor("cpu")
        ref3 = (x_probe.unsqueeze(-1) - lut3).abs().argmin(dim=-1).to(torch.int32)
        got3 = sum((x_probe > tk).to(torch.int32) for tk in NF3_MIDPOINTS_7)
        self.assertTrue(torch.equal(ref3, got3))
        lut4 = nf4_lut16_tensor("cpu")
        ref4 = (x_probe.unsqueeze(-1) - lut4).abs().argmin(dim=-1).to(torch.int32)
        got4 = torch.bucketize(x_probe, torch.tensor(NF4_MIDPOINTS_15, dtype=torch.float32), right=False).to(torch.int32)
        self.assertTrue(torch.equal(ref4, got4))

        # 3. Bit-exact w_DNA prior parity across sample areas/archetypes
        for ai, ari in ((0, 0), (12, 0), (43, 1), (60, 2), (63, 3)):
            u = philox_2x32_uniform((256, 6), device="cpu", step_seed=(ai * 131 + ari * 17) & 0xFFFFFFFF, key=0x51A7BEEF)
            w_ref = _BASE_LAMINAR_TAPS_CPU * (0.75 + 0.50 * u)
            if ari == 2:
                tid = torch.arange(256)
                for k, off in enumerate((-1, 1, -3, 3, -32, 32)):
                    if k in (1, 3, 5):
                        w_ref[:, k] = 0.0
                    else:
                        w_ref[(tid + off) < 0, k] = 0.0
            self.assertTrue(torch.equal(genomic_w_dna_prior(ai, ari, device="cpu"), w_ref))

        # 4. Empty tensor safety + CUDA/CPU device-native round-trip
        self.assertEqual(tuple(pack_base3_6tap_10bit(torch.empty((0, 256, 6), dtype=torch.int8)).shape), (0, 320))
        self.assertEqual(tuple(unpack_base3_6tap_10bit(torch.empty((0, 320), dtype=torch.uint8)).shape), (0, 256, 6))
        p_empty, s_empty = pack_spinors_nf3_384b(torch.empty((0, 256, 4)))
        self.assertEqual((tuple(p_empty.shape), tuple(s_empty.shape)), ((0, 384), (0, 8)))
        self.assertEqual(tuple(unpack_spinors_nf3_384b(p_empty, s_empty).shape), (0, 256, 4))

        gen = torch.Generator().manual_seed(20270301)
        b = 16
        psi_c = torch.randn((b, 256, 4), generator=gen)
        psi_c = psi_c / psi_c.norm(dim=-1, keepdim=True).clamp_min(1e-6) * math.sqrt(0.5)
        taps_c = torch.randint(0, 0x1000000, (b, 256), generator=gen, dtype=torch.int32)
        scales_c = torch.full((b, 8), 0.25, dtype=torch.float16)
        wo_c = torch.ones((b,), dtype=torch.float16)
        om_c = torch.linspace(0.6, 1.8, 256).unsqueeze(0).expand(b, 256).contiguous()
        area_c = torch.arange(b, dtype=torch.int32) % 64
        arch_c = torch.zeros((b,), dtype=torch.uint8)
        gens_c = torch.arange(b, dtype=torch.int32)
        raw_cpu = pack_mote_batch_to_768b_v3(
            psi_bx256x4=psi_c, area_id_b=area_c, archetype_b=arch_c, generation_b=gens_c,
            w_out_scale_b_fp16=wo_c, omega_bx256=om_c, scales_bx8_fp16=scales_c, nf4_taps_bx256_i32=taps_c,
        )
        unp_cpu = unpack_mote_batch_from_768b_v3(raw_cpu)
        cos_nf3 = float(torch.nn.functional.cosine_similarity(psi_c.reshape(-1, 4), unp_cpu["psi"].reshape(-1, 4), dim=-1).mean().item())
        self.assertGreater(cos_nf3, 0.985)

        if torch.cuda.is_available():
            dev = torch.device("cuda:0")
            raw_gpu = pack_mote_batch_to_768b_v3(
                psi_bx256x4=psi_c.to(dev), area_id_b=area_c.to(dev), archetype_b=arch_c.to(dev),
                generation_b=gens_c.to(dev), w_out_scale_b_fp16=wo_c.to(dev), omega_bx256=om_c.to(dev),
                scales_bx8_fp16=scales_c.to(dev), nf4_taps_bx256_i32=taps_c.to(dev),
            )
            self.assertEqual(raw_gpu.device.type, "cuda")
            self.assertTrue(torch.equal(raw_gpu.cpu(), raw_cpu))
            unp_gpu = unpack_mote_batch_from_768b_v3(raw_gpu)
            self.assertEqual(unp_gpu["psi"].device.type, "cuda")
            self.assertTrue(torch.equal(unp_gpu["nf4_taps_u32"].cpu(), unp_cpu["nf4_taps_u32"]))

        # 5. Half-address 1-bit XOR parity recovery & zero-carry unsigned ternary MAC + L1 guard
        bits = torch.randint(0, 2, (256, 8), generator=gen, dtype=torch.int32)
        p_tot = bits.sum(dim=-1) & 1
        self.assertTrue(torch.equal(half_address_xor_parity_recover(p_tot, bits[:, 1:]), bits[:, 0]))

        g16k = check_16384_mac_int32_l1_guard(INT32_L1_SAFE_MAX_TERNARY_MACS)
        self.assertTrue(bool(g16k["safe_int32"]))
        self.assertEqual(int(g16k["worst_case_l1"]), 536_871_168)

        devs = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
        for ds in devs:
            wt = torch.randint(-1, 2, (32, 256), generator=gen, dtype=torch.int32).to(ds)
            xi = torch.randint(-127, 128, (256, 16), generator=gen, dtype=torch.int32).to(ds)
            y_zc = offset_balanced_unsigned_ternary_mac(wt, xi)
            y_ref = (wt.cpu().to(torch.int64) @ xi.cpu().to(torch.int64)).to(ds)
            self.assertTrue(torch.equal(y_zc, y_ref))
        # Vector 1D path
        w1 = torch.randint(-1, 2, (8, 64), generator=gen, dtype=torch.int32)
        x1 = torch.randint(-100, 100, (64,), generator=gen, dtype=torch.int32)
        self.assertTrue(torch.equal(offset_balanced_unsigned_ternary_mac(w1, x1), w1.to(torch.int64) @ x1.to(torch.int64)))

    def test_03_start_frozen_adapter_guard_and_wit_product_streaming_fold(self) -> None:
        gen = torch.Generator().manual_seed(20270302)
        a_delta = torch.randn((16, 16), generator=gen, dtype=torch.float64)
        c_anchor = torch.randn((16, 16), generator=gen, dtype=torch.float64) * 5.0
        res = apply_regulated_adapter_counterterm(a_delta, c_anchor, eta=1e-4)
        self.assertLess(float(res["cancellation_err"]), 1e-10)
        self.assertGreater(float(res["phantom_drift_prevented_norm"]), 10.0)

        guard = StartFrozenRegulatedAdapterGuard(default_eta=1e-4)
        guard.snapshot_quiescent_anchor(7, c_anchor)
        # Zero delta -> exact 0.0 unlearning drift
        same = guard.consolidate_regulated_boundary(7, c_anchor)
        self.assertTrue(bool(same["zero_unlearning_at_zero_delta"]))
        self.assertEqual(float((same["consolidated_weights"] - c_anchor).abs().max().item()), 0.0)
        # Mismatched regulator MUST raise (blocking -C phantom drift)
        with self.assertRaises(ValueError):
            guard.consolidate_regulated_boundary(7, c_anchor + a_delta, eta_plastic=1e-4, eta_counterterm=1e-6)
        ok = guard.consolidate_regulated_boundary(7, c_anchor + a_delta)
        self.assertLess(float(ok["cancellation_err"]), 1e-10)

        # Wit-Product <= 36-slice suffix-checkpoint streaming verification fold (355 cols -> 10 slices)
        a_fold = torch.randint(-50, 51, (16, 355), generator=gen, dtype=torch.float64)
        x_fold = torch.randint(-50, 51, (355,), generator=gen, dtype=torch.float64)
        exact = a_fold @ x_fold
        fold = wit_product_streaming_verify_fold(a_fold, x_fold, slice_width=36, expected=exact, tol=1e-12)
        self.assertTrue(bool(fold["verified"]))
        self.assertEqual(int(fold["n_slices"]), 10)
        self.assertEqual(int(fold["peak_live_blocks"]), 1)
        self.assertLessEqual(int(fold["max_slice_cols"]), WIT_PRODUCT_MAX_SLICE)
        with self.assertRaises(ValueError):
            wit_product_streaming_verify_fold(a_fold, x_fold, slice_width=37)

        # End-to-end MultiTierSlabPager streaming fold verification
        pool = SparseMoteColumnPool(n_motes=4, device="cpu", tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY, max_awake=4)
        try:
            pager = MultiTierSlabPager(pool, max_virtual_motes=80, warm_ram_capacity_motes=80)
            pager.allocate_virtual_motes(80)
            chk = pager.verify_warm_slab_streaming_fold(list(range(80)), slice_width=36)
            self.assertEqual(int(chk["n_slices"]), 3)
            self.assertEqual(int(chk["peak_live_blocks"]), 1)
            ref_sum = pager.warm_slab_u8[:80].to(torch.float64).sum(dim=0)
            self.assertLess(float((chk["accumulator"] - ref_sum).abs().max().item()), 1e-9)
        finally:
            pool.control_plane.close()

    def test_04_bilateral_s4_hopf_mincyc_real_branch_apositive_and_delta5_cubature(self) -> None:
        gen = torch.Generator().manual_seed(20270303)
        pl = torch.randn((512, 4), generator=gen, dtype=torch.float64)
        pr = torch.randn((512, 4), generator=gen, dtype=torch.float64)
        hs4 = quaternionic_hopf_s4_bilateral_readout(pl, pr)
        self.assertEqual(tuple(hs4.shape), (512, 5))
        self.assertLess(float((hs4.norm(dim=-1) - 1.0).abs().max().item()), 1e-12)
        # Common-mode left-SU(2) invariance
        g_raw = torch.randn((512, 4), generator=gen, dtype=torch.float64)
        g_u = g_raw / g_raw.norm(dim=-1, keepdim=True)
        from mote.callosum import _qmul_cd
        hs4_rot = quaternionic_hopf_s4_bilateral_readout(_qmul_cd(g_u, pl), _qmul_cd(g_u, pr))
        self.assertLess(float((hs4_rot - hs4).abs().max().item()), 1e-12)
        # Relative Z_2 spinor sign retention
        hs4_neg = quaternionic_hopf_s4_bilateral_readout(pl, -pr)
        self.assertLess(float((hs4_neg[:, :4] + hs4[:, :4]).abs().max().item()), 1e-12)
        self.assertLess(float((hs4_neg[:, 4] - hs4[:, 4]).abs().max().item()), 1e-12)
        # Vacuum maps cleanly to north pole
        vac = quaternionic_hopf_s4_bilateral_readout(torch.zeros((1, 4)), torch.zeros((1, 4)))
        self.assertEqual(vac[0].tolist(), [0.0, 0.0, 0.0, 0.0, 1.0])

        # Non-split mod 12 / mod 120 Heisenberg order commutator
        e1 = torch.tensor([0.0, 1.0, 0.0, 0.0])
        e2 = torch.tensor([0.0, 0.0, 1.0, 0.0])
        hb = heisenberg_bilateral_order_commutator(e1, e2, odd_level_m=7)
        self.assertGreater(float(hb["commutator_norm_max"]), 1.5)
        self.assertTrue(bool(hb["non_split_mod12"]))
        self.assertTrue(bool(hb["non_split_mod120"]))

        # Real-Branch transport-before-averaging eliminates gauge shear defect
        u_lr = torch.tensor([0.0, 1.0, 0.0, 0.0], dtype=torch.float64)
        pr_base = torch.randn((32, 4), generator=gen, dtype=torch.float64)
        pl_gauge = _qmul_cd(u_lr.expand_as(pr_base), pr_base)
        rb = real_branch_transport_consolidate(pl_gauge, pr_base, link_u_lr_4=u_lr)
        self.assertLess(float(rb["transported_defect"]), 1e-12)
        self.assertGreater(float(rb["naive_untransported_defect"]), 0.5)

        # Poincare-ball MinCyc S^4 unit norm + single-pole boundary vacuum pin
        u_raw = torch.randn((256, 3), generator=gen, dtype=torch.float64)
        u_dir = u_raw / u_raw.norm(dim=-1, keepdim=True)
        u_in = u_dir * (torch.rand((256, 1), generator=gen, dtype=torch.float64) * 0.98)
        t_ph = torch.randn((256, 1), generator=gen, dtype=torch.float64) * 5.0
        mc = poincare_mincyc_s4_loop(u_in, t_ph)
        self.assertLess(float((mc.norm(dim=-1) - 1.0).abs().max().item()), 1e-12)
        mc_bdry = poincare_mincyc_s4_loop(u_dir, t_ph)
        pole = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
        self.assertLess(float((mc_bdry - pole).abs().max().item()), 1e-12)
        mc_ext = poincare_mincyc_s4_loop(u_dir * 1.5, t_ph, pin_exterior_to_pole=True)
        self.assertLess(float((mc_ext - pole).abs().max().item()), 1e-12)

        # A-Positive DC vacuum guard annihilates flat idle states to exact 0.0
        dc_idle = torch.full((4, 16), 3.25, dtype=torch.float64)
        self.assertEqual(float(augmentation_ideal_vacuum_guard(dc_idle).abs().max().item()), 0.0)

        # 84-node 3-warp exact degree-7 Delta_5 cubature across all 14 degree-7 partitions
        nodes, weights = simplex_delta5_84_nodes_and_weights()
        self.assertEqual(tuple(nodes.shape), (SIMPLEX_DELTA5_CUBATURE_NODE_COUNT, 6))
        self.assertEqual(int(weights.numel()), 84)
        self.assertLess(abs(float(weights.sum().item()) - 1.0), 1e-12)
        n_pad, w_pad = simplex_delta5_84_nodes_and_weights(pad_to_3warps=True)
        self.assertEqual((tuple(n_pad.shape), tuple(w_pad.shape)), ((96, 6), (96,)))
        partitions = [
            (7, 0, 0, 0, 0, 0), (6, 1, 0, 0, 0, 0), (5, 2, 0, 0, 0, 0), (5, 1, 1, 0, 0, 0),
            (4, 3, 0, 0, 0, 0), (4, 2, 1, 0, 0, 0), (4, 1, 1, 1, 0, 0), (3, 3, 1, 0, 0, 0),
            (3, 2, 2, 0, 0, 0), (3, 2, 1, 1, 0, 0), (3, 1, 1, 1, 1, 0), (2, 2, 2, 1, 0, 0),
            (2, 2, 1, 1, 1, 0), (2, 1, 1, 1, 1, 1),
        ]
        for exps in partitions:
            approx = float(
                integrate_simplex_delta5_degree7(
                    lambda xn, e=exps: torch.prod(torch.stack([xn[:, i] ** e[i] for i in range(6)], dim=-1), dim=-1)
                ).item()
            )
            exact = math.factorial(5) * math.prod(math.factorial(a) for a in exps) / math.factorial(12)
            self.assertLess(abs(approx - exact), 1e-13)

        # Claustrum_GNW (area_id=43) consolidation via cluster runner & service
        gnw = claustrum_gnw_s4_cubature_consolidate(pl[:4], pr[:4])
        self.assertEqual(gnw["area_id"], CLAUSTRUM_GNW_AREA_ID)
        self.assertEqual(gnw["cubature_node_count"], 84)
        self.assertTrue(math.isfinite(float(gnw["cubature_energy"])))
        tori = ToriMind(pool_capacity_motes=64, device="cpu")
        svc = RightHemisphereCompanionService(Phase1ClusterConfig.for_loopback_test(), pool_capacity_motes=64, device="cpu")
        runner = Phase1BilateralClusterRunner(tori, Phase1ClusterConfig.for_loopback_test())
        try:
            self.assertEqual(runner.consolidate_claustrum_gnw_s4(pl[:2])["area_id"], 43)
            self.assertEqual(svc.consolidate_claustrum_gnw_s4(pl[:2])["area_id"], 43)
        finally:
            runner.close()
            svc.stop()
            tori.close()

    def test_05_feedback_rank_fermat_jetring_clifford_24bucket_and_modular_cert(self) -> None:
        # 1. Feedback-safe weighted termination rank N = deg + 2*wt
        self.assertEqual(compute_feedback_termination_rank(5, 3), 11)
        ok = validate_feedback_safe_weighted_rank(
            ["a", "b", "c"],
            [("a", "b"), ("b", "c")],
            [("c", "b"), ("b", "a", 1, -1)],
            root_anchors=["a"],
            initial_weight=4,
        )
        self.assertTrue(bool(ok["feedback_safe"]))
        with self.assertRaises(ZPDFeedbackRankError):
            validate_feedback_safe_weighted_rank(["a", "b"], [("a", "b")], [("b", "a", 2, -1)])
        with self.assertRaises(ZPDFeedbackRankError):
            validate_feedback_safe_weighted_rank(["a", "b"], [("a", "b")], [("b", "a", -1, 0)])

        # 2. Division-free Fermat-65537 reduction & bounded CSR truncated jet-ring Cauchy product
        gen = torch.Generator().manual_seed(20270304)
        vals = torch.randint(0, 1 << 40, (2048,), generator=gen, dtype=torch.int64)
        self.assertTrue(torch.equal(fermat_65537_reduce(vals), vals % FERMAT_PRIME_65537))
        self.assertEqual(fermat_65537_reduce(-1), 65_536)
        self.assertEqual(fermat_65537_reduce(65_537), 0)

        a_d = torch.randint(0, 65537, (8, 3), generator=gen, dtype=torch.int64)
        b_d = torch.randint(0, 65537, (8, 3), generator=gen, dtype=torch.int64)
        c_d = torch.randint(0, 65537, (8, 3), generator=gen, dtype=torch.int64)
        ja = Fermat65537CSRJetRing.from_dense(a_d, max_degree=2)
        jb = Fermat65537CSRJetRing.from_dense(b_d, max_degree=2)
        jc = Fermat65537CSRJetRing.from_dense(c_d, max_degree=2)
        lhs = ja.cauchy_mul(jb).cauchy_mul(jc).to_dense()
        rhs = ja.cauchy_mul(jb.cauchy_mul(jc)).to_dense()
        self.assertTrue(torch.equal(lhs, rhs))
        self.assertLessEqual(ja.nnz, 8 * 3)

        # 3. Materialization-free 24-bucket Clifford grade-phase sandwich vs dense Cl(1,3) matrix
        def _blade_mat(mask: int) -> torch.Tensor:
            m = torch.zeros((16, 16), dtype=torch.float64)
            for b in range(16):
                swaps = sum(((mask >> i) & 1) and ((b >> j) & 1) for i in range(4) for j in range(i))
                neg = sum(((mask >> k) & 1) and ((b >> k) & 1) for k in (1, 2, 3))
                m[mask ^ b, b] = 1.0 if ((swaps + neg) % 2 == 0) else -1.0
            return m

        xc = torch.randn((4, 16), generator=gen, dtype=torch.float64)
        yc = torch.randn((4, 16), generator=gen, dtype=torch.float64)
        for m_idx in (0, 1, 5, 9, 15):
            res_b = clifford_24bucket_grade_phase_sandwich(xc, yc, blade_mask=m_idx)
            self.assertEqual(res_b["n_buckets"], CLIFFORD_GRADE_PHASE_BUCKETS)
            self.assertFalse(bool(res_b["matrix_materialized"]))
            gm = _blade_mat(m_idx)
            dense_v = float((xc * (yc @ gm.T)).sum().item())
            self.assertLess(abs(float(res_b["value"]) - dense_v), 1e-11)

        # Koszul binary quaternion commutator Jacobi identity
        qa = torch.randn((128, 4), generator=gen, dtype=torch.float64)
        qb = torch.randn((128, 4), generator=gen, dtype=torch.float64)
        qc = torch.randn((128, 4), generator=gen, dtype=torch.float64)
        self.assertLess(koszul_quat_jacobi_defect(qa, qb, qc), 1e-12)

        # 4. Base-2^32 packed modular right-inverse rank certificate (rectangular + tamper guard)
        a_rect = torch.tensor(
            [[3, 5, 1, 2], [2, 7, 4, 1], [1, 2, 9, 3]],
            dtype=torch.int64,
        )
        cert = build_packed_modular_right_inverse_certificate(a_rect, prime=1009)
        self.assertEqual(cert["rank"], 3)
        self.assertTrue(verify_packed_modular_right_inverse_certificate(a_rect, cert))
        # Tamper quotient -> rejected
        bad_cert = dict(cert)
        bad_cert["q_packed"] = [cert["q_packed"][0] + 1] + list(cert["q_packed"][1:])
        self.assertFalse(verify_packed_modular_right_inverse_certificate(a_rect, bad_cert))
        # Rank-deficient matrix raises ValueError
        with self.assertRaises(ValueError):
            build_packed_modular_right_inverse_certificate([[1, 2], [2, 4]], prime=257)

    def test_06_scale_bench_v11_reports_all_five_rungs_and_v3_speedup(self) -> None:
        dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        res = run_five_rung_scale_benchmark(device=dev_str, dma_iters=4, codec_batch_motes=64, step_iters=2)
        self.assertEqual(len(res["rungs"]), 5)
        self.assertTrue(bool(res["codecs"]["v2_1536b_tap_exact"]))
        self.assertGreater(float(res["codecs"]["nf3_spinor_cos"]), 0.985)
        self.assertEqual(float(res["codecs"]["cb_6bit_bytes_per_cell"]), 0.75)
        txt = format_five_rung_report(res)
        self.assertIn(f"scale-bench v{__version__}", txt)
        if torch.cuda.is_available():
            # Full 2 MiB slab benchmark confirms massive speedup over v1.0.0's 8.4 MB/s
            gen = torch.Generator().manual_seed(20261231)
            b = MOTES_PER_COLD_EXTENT_V3
            dev = torch.device("cuda:0")
            psi = torch.randn((b, 256, 4), generator=gen, dtype=torch.float32)
            psi = (psi / psi.norm(dim=-1, keepdim=True).clamp_min(1e-6) * math.sqrt(0.5)).to(dev)
            taps = torch.randint(0, 0x1000000, (b, 256), generator=gen, dtype=torch.int32).to(dev)
            scales = torch.full((b, 8), 0.25, dtype=torch.float16, device=dev)
            wo = torch.ones((b,), dtype=torch.float16, device=dev)
            om = torch.linspace(0.6, 1.8, 256, device=dev).unsqueeze(0).expand(b, 256).contiguous()
            area = (torch.arange(b, dtype=torch.int32, device=dev) % 64)
            arch = torch.zeros((b,), dtype=torch.uint8, device=dev)
            gens = torch.zeros((b,), dtype=torch.int32, device=dev)
            # Warm-up
            _ = unpack_mote_batch_from_768b_v3(
                pack_mote_batch_to_768b_v3(
                    psi_bx256x4=psi, area_id_b=area, archetype_b=arch, generation_b=gens,
                    w_out_scale_b_fp16=wo, omega_bx256=om, scales_bx8_fp16=scales, nf4_taps_bx256_i32=taps,
                )
            )
            torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            raw = pack_mote_batch_to_768b_v3(
                psi_bx256x4=psi, area_id_b=area, archetype_b=arch, generation_b=gens,
                w_out_scale_b_fp16=wo, omega_bx256=om, scales_bx8_fp16=scales, nf4_taps_bx256_i32=taps,
            )
            _ = unpack_mote_batch_from_768b_v3(raw)
            torch.cuda.synchronize(dev)
            mb_s = (raw.numel() * 2) / max(1e-9, time.perf_counter() - t0) / 1e6
            self.assertGreater(mb_s, 84.0)  # >= 10x speedup over v1.0.0's 8.4 MB/s!

    def test_07_v11_audit_regressions(self) -> None:
        # 1. Forged rank-deficient modular cert rejected; composite/zero primes rejected
        bad_cert = {
            "prime": 2147483647,
            "shape": (2, 2),
            "base": 1 << 32,
            "b_packed": [2147483646, 2],
            "q_packed": [1, 0],
        }
        self.assertFalse(verify_packed_modular_right_inverse_certificate([[1, 1], [2, 2]], bad_cert))
        self.assertFalse(verify_packed_modular_right_inverse_certificate([[1]], {"prime": 0, "shape": (1, 1), "base": 1 << 32, "b_packed": [1], "q_packed": [0]}))
        with self.assertRaises(ValueError):
            build_packed_modular_right_inverse_certificate([[2, 1], [1, 1]], prime=15)

        # 2. fermat_65537_reduce handles INT64_MIN & huge Python ints accurately
        int64_min = -(1 << 63)
        self.assertEqual(int(fermat_65537_reduce(torch.tensor([int64_min], dtype=torch.int64)).item()), int64_min % 65_537)
        huge = (1 << 200) + 12345
        self.assertEqual(fermat_65537_reduce(huge), huge % 65_537)

        # 3. NF4 NaN maps to 0 (matching v1.0.0 argmin), scalar w_DNA returns fresh clone
        from mote.nf4 import _quantize_to_nf4_indices
        q_nan = _quantize_to_nf4_indices(torch.tensor([float("nan")]), nf4_lut16_tensor("cpu"))
        self.assertEqual(int(q_nan.item()), 0)
        w_a = genomic_w_dna_prior(0, 0, device="cpu")
        orig_0 = float(w_a[0, 0].item())
        w_a[0, 0] = 999.0
        self.assertEqual(float(genomic_w_dna_prior(0, 0, device="cpu")[0, 0].item()), orig_0)

        # 4. offset_balanced_unsigned_ternary_mac rejects INT64_MIN & huge floats; exact >2^52 on CUDA
        with self.assertRaises(ValueError):
            offset_balanced_unsigned_ternary_mac(torch.tensor([[1, 0]]), torch.tensor([[int64_min], [0]], dtype=torch.int64))
        with self.assertRaises(ValueError):
            offset_balanced_unsigned_ternary_mac(torch.tensor([[1, 0]]), torch.tensor([[1e30], [0.0]], dtype=torch.float64))
        if torch.cuda.is_available():
            big_x = torch.tensor([[(1 << 53) + 1], [0]], dtype=torch.int64, device="cuda:0")
            big_w = torch.tensor([[1, -1]], dtype=torch.int32, device="cuda:0")
            self.assertEqual(int(offset_balanced_unsigned_ternary_mac(big_w, big_x).item()), (1 << 53) + 1)

        # 5. StartFrozenRegulatedAdapterGuard accepts finite float64 > 3.4e38; pager rejects negative slot
        g = StartFrozenRegulatedAdapterGuard()
        g.snapshot_quiescent_anchor(0, torch.tensor([1e100], dtype=torch.float64))
        self.assertTrue(g.has_anchor(0))
        pool = SparseMoteColumnPool(n_motes=4, device="cpu", tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY, max_awake=4)
        try:
            pager = MultiTierSlabPager(pool, max_virtual_motes=4, warm_ram_capacity_motes=4)
            with self.assertRaises(IndexError):
                pager.verify_warm_slab_streaming_fold([-1])
        finally:
            pool.control_plane.close()

        # 6. Non-finite / empty guards on S^4 callosum & Claustrum_GNW
        with self.assertRaises(ValueError):
            quaternionic_hopf_s4_bilateral_readout(torch.tensor([[float("inf"), 0.0, 0.0, 0.0]]), torch.zeros((1, 4)))
        with self.assertRaises(ValueError):
            poincare_mincyc_s4_loop(torch.zeros((1, 3)), float("inf"))
        with self.assertRaises(ValueError):
            claustrum_gnw_s4_cubature_consolidate(torch.empty((0, 4)), torch.empty((0, 4)))


if __name__ == "__main__":
    unittest.main()
