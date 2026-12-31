# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Mote v1.0.0 (Whole-Brain Substrate 1.0) & QCPF v2.0.0 integration test suite.

Covers Modules 23-24 (`6` Lean modules / `52` theorems), `v3_genomic_ternary` (`768 B`),
`v3_hybrid_pfc_nf4`, `v2_full_nf4_86b`, `6-bit` (`0.75 B/cell`) 2-sparse cerebellum,
symmetric 2-GEMM `BF16->FP32` Ozaki *Polar Express*, Gram-free Lie preconditioner,
Naturality-Prism, `4D` `SU(2)` Godement + zero-bias `[Maybe Spinor]` RPC, asymmetric
`2:1` RAM shard config, 2D Hypergrid `t1+t2-1` anchor skeleton, Pascal Lax Gray fusion,
clamped PL shear, source-positive DAG anchoring, live 5-rung benchmark, and attribution.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

import torch

from mote import (
    CEREBELLUM_MODE_NF4_2B,
    CEREBELLUM_MODE_SPARSE_TERNARY_6BIT,
    HUMAN_CEREBELLUM_NEURONS,
    HUMAN_WHOLE_BRAIN_86_11B_NEURONS,
    MOTES_PER_COLD_EXTENT_V2,
    MOTES_PER_COLD_EXTENT_V3,
    MOTE_V2_ACTIVE_BYTES,
    MOTE_V2_QUIESCENT_BYTES,
    MOTE_V3_QUIESCENT_BYTES,
    TILE_FORMAT_V1,
    TILE_FORMAT_V2_FULL_NF4_86B,
    TILE_FORMAT_V2_POST_FP32,
    TILE_FORMAT_V3_GENOMIC_TERNARY,
    TILE_FORMAT_V3_HYBRID_PFC_NF4,
    TWO_SPARSE_4ZONE_TERNARY_LUT33,
    AsymmetricClusterShardConfig,
    DualPCRamConfig,
    GramFreePrewhitenedLiePreconditioner,
    Hypergrid2DAnchorSkeleton,
    Hypergrid3DPairwiseAnchorRouter,
    MarrAlbus4ClawCerebellum,
    MoteColumnSpec,
    MultiTierSlabPager,
    NaturalityPrismCategorizer,
    Phase1BilateralClusterRunner,
    Phase1ClusterConfig,
    RightHemisphereCompanionService,
    ToriMind,
    ZPDUnanchoredComponentError,
    __version__,
    auto_select_whole_brain_tile_mode,
    clamped_pl_lower_triangular_shear,
    clamped_pl_lower_triangular_unshear,
    decode_2sparse_4zone_6bit,
    encode_2sparse_4zone_6bit,
    format_five_rung_report,
    genomic_w_dna_prior,
    godement_su2_interchange_step,
    is_hybrid_nf4_area,
    ozaki_symmetric_bf16_gram,
    pack_6bit_codes_to_bytes,
    pack_base3_6tap_10bit,
    pack_hybrid_2mib_extent,
    pack_mote_batch_to_768b_v3,
    pack_mote_batch_to_1536b_v2,
    pack_sparse_maybe_spinors,
    pack_spinors_nf3_384b,
    pascal_lax_gray_fuse,
    pascal_lax_gray_matrix,
    pascal_lax_gray_unfuse,
    polar_express_ozaki_bf16,
    run_five_rung_scale_benchmark,
    sparse_zero_bias_linear,
    ternary_deadzone_snap,
    unpack_6bit_codes_from_bytes,
    unpack_base3_6tap_10bit,
    unpack_hybrid_2mib_extent,
    unpack_mote_batch_from_768b_v3,
    unpack_sparse_maybe_spinors,
    unpack_spinors_nf3_384b,
    validate_source_positive_dag_anchoring,
)
from mote.column_engine import SparseMoteColumnPool
from mote.holon_store import EXTENT_ALIGN_BYTES, CoWMerkleCartridgeStore
from mote.slab_pager import COLD_EXTENT_HEADER_BYTES

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestV10QCPFv2WholeBrain(unittest.TestCase):
    def test_01_lean_6_modules_52_theorems_version_and_attribution(self) -> None:
        self.assertGreaterEqual(tuple(int(x) for x in __version__.split(".")[:3]), (1, 0, 0))
        lock = json.loads((REPO_ROOT / "lean" / "MoteInvariants" / "SPEC_LOCK.json").read_text(encoding="utf-8"))
        self.assertEqual(lock["lean_version"], "4.14.0")
        self.assertFalse(lock["mathlib"])
        self.assertGreaterEqual(len(lock["files"]), 6)
        self.assertGreaterEqual(sum(len(v) for v in lock["theorems"].values()), 52)
        self.assertEqual(len(lock["theorems"]["OzakiGramFreeGenomicTernaryAndGodement.lean"]), 8)
        self.assertEqual(len(lock["theorems"]["HypergridPascalGrayAndAnchoring.lean"]), 6)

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

        # Immutable v0.8 tripwire untouched vs v0.7.5-fixes
        proc = subprocess.run(
            ["git", "diff", "v0.7.5-fixes", "--", "tests/test_v08_five_fixes.py"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(proc.stdout, "")

    def test_02_genomic_ternary_768b_exact_2mib_and_hybrid_slabs(self) -> None:
        # Exact 2 MiB math (0 wasted bytes in both v2 and v3!)
        self.assertEqual(MOTE_V3_QUIESCENT_BYTES, 768)
        self.assertEqual(MOTES_PER_COLD_EXTENT_V3, 2_730)
        self.assertEqual(COLD_EXTENT_HEADER_BYTES + MOTES_PER_COLD_EXTENT_V3 * MOTE_V3_QUIESCENT_BYTES, EXTENT_ALIGN_BYTES)
        self.assertEqual(COLD_EXTENT_HEADER_BYTES + MOTES_PER_COLD_EXTENT_V2 * MOTE_V2_QUIESCENT_BYTES, EXTENT_ALIGN_BYTES)

        # Auto-mode selection boundary (>= 160 GiB -> Full-NF4 86B)
        self.assertEqual(auto_select_whole_brain_tile_mode(173.0), TILE_FORMAT_V2_FULL_NF4_86B)
        self.assertEqual(auto_select_whole_brain_tile_mode(160.0), TILE_FORMAT_V2_FULL_NF4_86B)
        self.assertEqual(auto_select_whole_brain_tile_mode(109.0), TILE_FORMAT_V3_GENOMIC_TERNARY)
        self.assertEqual(
            auto_select_whole_brain_tile_mode(135.0, prefer_hybrid_below_160=True),
            TILE_FORMAT_V3_HYBRID_PFC_NF4,
        )
        self.assertEqual(
            auto_select_whole_brain_tile_mode(109.0, prefer_hybrid_below_160=True),
            TILE_FORMAT_V3_GENOMIC_TERNARY,
        )
        self.assertTrue(MoteColumnSpec(tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY).fits_l2_budget())
        self.assertTrue(MoteColumnSpec(tile_format=TILE_FORMAT_V3_HYBRID_PFC_NF4).fits_l2_budget())
        self.assertTrue(MoteColumnSpec(tile_format=TILE_FORMAT_V2_FULL_NF4_86B).fits_l2_budget())
        self.assertEqual(MoteColumnSpec(tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY).mote_hot_bytes, MOTE_V2_ACTIVE_BYTES)
        self.assertEqual(MoteColumnSpec(tile_format=TILE_FORMAT_V1).mote_quiescent_bytes, 2_560)

        # Odd-antisymmetric ternary dead-zone snap & exact 10-bit base-3 bijection
        gen = torch.Generator().manual_seed(20270201)
        d = torch.randn((1024,), generator=gen)
        s_pos = ternary_deadzone_snap(d, 0.25)
        s_neg = ternary_deadzone_snap(-d, 0.25)
        self.assertTrue(torch.equal(s_neg, -s_pos))
        self.assertTrue(bool((ternary_deadzone_snap(torch.tensor([-0.24, 0.0, 0.24]), 0.25) == 0).all().item()))
        t_in = torch.randint(-1, 2, (16, 256, 6), generator=gen, dtype=torch.int8)
        t_pack = pack_base3_6tap_10bit(t_in)
        self.assertEqual(tuple(t_pack.shape), (16, 320))
        self.assertTrue(torch.equal(t_in, unpack_base3_6tap_10bit(t_pack)))

        # 4xNF3 spinor packing cosine > 0.985
        psi = torch.randn((32, 256, 4), generator=gen)
        psi = psi / psi.norm(dim=-1, keepdim=True) * math.sqrt(0.5)
        p_nf3, sc_nf3 = pack_spinors_nf3_384b(psi)
        self.assertEqual(tuple(p_nf3.shape), (32, 384))
        psi_rec = unpack_spinors_nf3_384b(p_nf3, sc_nf3)
        cos_nf3 = float(torch.nn.functional.cosine_similarity(psi.reshape(-1, 4), psi_rec.reshape(-1, 4), dim=-1).mean().item())
        self.assertGreater(cos_nf3, 0.985)

        # w_DNA prior exact 0.0 drift when delta == 0 + exact 768 B row pack/unpack
        w_dna = genomic_w_dna_prior(12, 0)
        w_dna_cb = genomic_w_dna_prior(60, 2)
        self.assertEqual(float(w_dna_cb[:, 1].abs().max().item()), 0.0)
        packed_dna = pack_mote_batch_to_768b_v3(
            psi_bx256x4=psi[:1],
            area_id_b=torch.tensor([12], dtype=torch.int32),
            archetype_b=torch.tensor([0], dtype=torch.uint8),
            generation_b=torch.tensor([3], dtype=torch.int32),
            w_out_scale_b_fp16=torch.tensor([0.8], dtype=torch.float16),
            omega_bx256=torch.linspace(0.7, 1.5, 256).unsqueeze(0),
            ternary_deltas_bx256x6=torch.zeros((1, 256, 6), dtype=torch.int8),
        )
        self.assertEqual(tuple(packed_dna.shape), (1, 768))
        unp_dna = unpack_mote_batch_from_768b_v3(packed_dna)
        self.assertEqual(float((unp_dna["weights_256x6"][0] - w_dna).abs().max().item()), 0.0)
        self.assertEqual(int(unp_dna["area_id"][0].item()), 12)
        self.assertEqual(int(unp_dna["generation"][0].item()), 3)

        # Mixed unified 2 MiB hybrid extent (1,536 B PFC/HPC/GNW + 768 B sensory/assoc)
        r_v3 = packed_dna[0].numpy().tobytes()
        r_v2 = pack_mote_batch_to_1536b_v2(
            psi_bx256x4=psi[:1],
            scales_bx8_fp16=torch.full((1, 8), 0.25, dtype=torch.float16),
            w_out_scale_b_fp16=torch.tensor([1.0], dtype=torch.float16),
            omega_bx256=torch.ones((1, 256)),
            area_id_b=torch.tensor([30], dtype=torch.int32),
            archetype_b=torch.tensor([0], dtype=torch.uint8),
            generation_b=torch.tensor([1], dtype=torch.int32),
            nf4_taps_bx256_i32=torch.randint(0, 0x1000000, (1, 256), generator=gen, dtype=torch.int32),
        )[0].numpy().tobytes()
        self.assertTrue(is_hybrid_nf4_area(30))  # DLPFC_BA46
        self.assertFalse(is_hybrid_nf4_area(0))  # V1_foveal
        mix_rows = [r_v2, r_v3] * 910  # 910 * (2 + 1) = 2,730 sub-slots == EXACT 2 MiB!
        ext_b, offs = pack_hybrid_2mib_extent(mix_rows, page_id=7)
        self.assertEqual(len(ext_b), EXTENT_ALIGN_BYTES)
        pid_out, entries = unpack_hybrid_2mib_extent(ext_b)
        self.assertEqual(pid_out, 7)
        self.assertEqual(len(entries), 1_820)
        self.assertEqual(entries[0][1], r_v2)
        self.assertEqual(entries[1][1], r_v3)
        self.assertEqual(offs[0], 0)
        self.assertEqual(offs[1], 2)

        # MultiTierSlabPager end-to-end v3_hybrid_pfc_nf4 cold flush & reload
        with tempfile.TemporaryDirectory(prefix="mote_v10_hyb_") as td:
            store = CoWMerkleCartridgeStore(td)
            pool = SparseMoteColumnPool(n_motes=4, device="cpu", tile_format=TILE_FORMAT_V3_HYBRID_PFC_NF4, max_awake=4)
            try:
                pager = MultiTierSlabPager(pool, max_virtual_motes=64, warm_ram_capacity_motes=64, cold_store=store)
                pager.allocate_virtual_motes(64)
                pager.awake_mode = False
                pages = pager.flush_warm_range_to_cold_sleep(list(range(64)))
                pager.awake_mode = True
                self.assertEqual(len(pages), 1)
                loaded, _ = pager.prefetch_to_vram([0, 30], current_tick=20)
                self.assertEqual(len(loaded), 2)
                self.assertTrue(bool(torch.isfinite(pool.psi_pool_bf16[loaded[0]].float()).all().item()))
            finally:
                pool.control_plane.close()

    def test_03_cerebellum_6bit_2sparse_bijection_and_48gib_fit(self) -> None:
        self.assertEqual(len(TWO_SPARSE_4ZONE_TERNARY_LUT33), 33)
        all_v = torch.tensor(TWO_SPARSE_4ZONE_TERNARY_LUT33, dtype=torch.int8)
        codes = encode_2sparse_4zone_6bit(all_v)
        self.assertEqual(int(codes.min().item()), 0)
        self.assertEqual(int(codes.max().item()), 32)
        self.assertTrue(torch.equal(decode_2sparse_4zone_6bit(codes), all_v))
        packed = pack_6bit_codes_to_bytes(codes)
        self.assertEqual(int(packed.numel()), (33 * 3 + 3) // 4)
        self.assertTrue(torch.equal(unpack_6bit_codes_from_bytes(packed, 33), codes))

        # Verify nnz > 2 projects cleanly onto top-2 zones
        enc_dense = encode_2sparse_4zone_6bit(torch.tensor([0.9, -0.1, 0.8, 0.2]))
        dec_dense = decode_2sparse_4zone_6bit(enc_dense).tolist()
        self.assertEqual(dec_dense, [1, 0, 1, 0])

        # Exact 0.75 B/cell live cerebellum object + forward/adapt
        cb = MarrAlbus4ClawCerebellum(n_cells=65_536, cerebellum_mode=CEREBELLUM_MODE_SPARSE_TERNARY_6BIT)
        self.assertEqual(cb.storage_bytes, (65_536 * 3) // 4)
        self.assertEqual(cb.bytes_per_cell, 0.75)
        gen = torch.Generator().manual_seed(7)
        mf = torch.randn((64,), generator=gen)
        out1 = cb.forward_sparse(mf)
        self.assertTrue(bool(torch.isfinite(out1["dentate_out"]).all().item()))
        step_mag = cb.adapt_climbing_error(
            out1["active_granule_ids"],
            out1["granule_activity"],
            torch.full((16,), 2.0),
            lr=1.0,
        )
        self.assertGreater(step_mag, 0.0)
        out2 = cb.forward_sparse(mf)
        self.assertTrue(bool(torch.isfinite(out2["dentate_out"]).all().item()))

        # Preserve 2 B/cell NF4 default mode & 48.22 GiB 69.03B audit
        audit_6b = MarrAlbus4ClawCerebellum.scaling_audit(
            HUMAN_CEREBELLUM_NEURONS,
            cerebellum_mode=CEREBELLUM_MODE_SPARSE_TERNARY_6BIT,
        )
        self.assertAlmostEqual(float(audit_6b["cell_storage_gib"]), 48.22, delta=0.02)
        audit_nf4 = MarrAlbus4ClawCerebellum.scaling_audit(
            HUMAN_CEREBELLUM_NEURONS,
            cerebellum_mode=CEREBELLUM_MODE_NF4_2B,
        )
        self.assertEqual(audit_nf4["bytes_per_cell"], 2.0)

    def test_04_ozaki_polar_express_gram_free_lie_and_naturality_prism(self) -> None:
        gen = torch.Generator().manual_seed(20261231)
        u_q, _ = torch.linalg.qr(torch.randn((64, 16), generator=gen, dtype=torch.float64))
        v_q, _ = torch.linalg.qr(torch.randn((16, 16), generator=gen, dtype=torch.float64))
        sv = torch.linspace(1.0, 0.05, 16, dtype=torch.float64)
        sv[-1] = 0.02  # weak 2% mode: lam_min = 4e-4
        x64 = (u_q * sv.unsqueeze(0)) @ v_q.T
        g_exact = x64.T @ x64
        g_oz = ozaki_symmetric_bf16_gram(x64.float())
        rel_err = float((g_oz.double() - g_exact).norm() / g_exact.norm())
        self.assertLess(rel_err, 5e-4)
        lam_oz = float(torch.linalg.eigvalsh(g_oz.double())[0].item())
        self.assertLess(abs(lam_oz - 0.0004) / 0.0004, 0.05)

        # Step-0 Ozaki Polar Express down to sigma_min = 0.01
        sv_pe = torch.logspace(-2.0, 0.0, 16, dtype=torch.float64)
        x_pe = ((u_q * sv_pe.unsqueeze(0)) @ v_q.T).float()
        pe_out = polar_express_ozaki_bf16(x_pe)
        self.assertEqual(pe_out.dtype, torch.bfloat16)
        sv_out = torch.linalg.svdvals(pe_out.double())
        self.assertGreater(float(sv_out.min().item()), 0.50)
        self.assertLess(float(sv_out.max().item()), 1.15)

        # Gram-free pre-whitened BF16 Lie preconditioner (2 B/entry, zero C_ema!)
        d = 16
        w_sqrt = torch.diag(torch.linspace(1.0, 40.0, d))
        q_rot, _ = torch.linalg.qr(torch.randn((d, d), generator=gen))
        cov_sqrt = q_rot @ w_sqrt @ q_rot.T
        prec = GramFreePrewhitenedLiePreconditioner(d, init_scale=0.25)
        self.assertEqual(prec.state_bytes, d * d * 2)
        for _ in range(180):
            z = torch.randn((4096, d), generator=gen)
            prec.step(z @ cov_sqrt, lr=0.35, use_sr=True)
        c_true = cov_sqrt.T @ cov_sqrt
        p_fp = prec.p_bf16.float()
        spec_err = float((p_fp.T @ c_true @ p_fp - torch.eye(d)).norm() / math.sqrt(d))
        self.assertLess(spec_err, 0.15)

        # Naturality-Prism 1-shot completion & split surprise EpistemicQuestion
        cat = NaturalityPrismCategorizer()
        g_t = torch.linalg.qr(torch.randn((4, 4), generator=gen)).Q
        a_b = torch.linalg.qr(torch.randn((4, 4), generator=gen)).Q
        f_s = a_b.T @ g_t @ a_b
        xa = torch.randn((4,), generator=gen)
        self.assertLess(cat.naturality_defect(xa, f_s, a_b, a_b, g_t), 1e-5)
        pred = cat.complete_one_shot(xa, a_b, g_t)
        r1 = cat.observe_and_check_split("tool_mug", pred, pred + torch.tensor([0.6, 0.0, 0.0, 0.0]), tick=10)
        self.assertFalse(bool(r1["should_split"]))
        r2 = cat.observe_and_check_split("tool_mug", pred, pred - torch.tensor([0.6, 0.0, 0.0, 0.0]), tick=11)
        self.assertTrue(bool(r2["should_split"]))
        self.assertIsNotNone(r2["question"])
        self.assertEqual(r2["question"].why_syndrome, "naturality_prism_category_split")

    def test_05_godement_maybe_spinor_ch1_rpc_and_asymmetric_2_1_shards(self) -> None:
        gen = torch.Generator().manual_seed(99)
        u = torch.randn((256, 4), generator=gen, dtype=torch.float64)
        p = torch.randn((256, 4), generator=gen, dtype=torch.float64)
        r = torch.randn((256, 4), generator=gen, dtype=torch.float64)
        god = godement_su2_interchange_step(u, p, r)
        self.assertLess(float(god["interchange_defect"]), 1e-12)
        self.assertAlmostEqual(float(god["octonion_8d_tear_ref"]), 2.0, places=12)

        # Zero-bias [Maybe Spinor] sparse packet compaction (8x smaller at 12.5% active)
        sp = torch.zeros((256, 4), dtype=torch.float32)
        act_idx = torch.randperm(256, generator=gen)[:24]
        sp[act_idx] = torch.randn((24, 4), generator=gen)
        pkt = pack_sparse_maybe_spinors(sp, use_bf16=True)
        self.assertLess(len(pkt), (256 * 16) // 10)  # > 10x smaller than dense FP32!
        rec = unpack_sparse_maybe_spinors(pkt)
        self.assertLess(float((rec - sp.to(torch.bfloat16).float()).abs().max().item()), 1e-6)
        w = torch.randn((16, 256), generator=gen)
        self.assertLess(float((sparse_zero_bias_linear(w, pkt) - (w @ rec)).abs().max().item()), 1e-5)
        self.assertEqual(float(sparse_zero_bias_linear(w, pack_sparse_maybe_spinors(torch.zeros((256, 4)))).abs().max().item()), 0.0)

        # Live loopback Ch1 sparse [Maybe Spinor] RPC
        tori = ToriMind(pool_capacity_motes=64, device="cpu")
        svc = RightHemisphereCompanionService(Phase1ClusterConfig.for_loopback_test(), pool_capacity_motes=64, device="cpu")
        try:
            p0, p1 = svc.start_background()
            runner = Phase1BilateralClusterRunner(tori, Phase1ClusterConfig.for_loopback_test())
            self.assertTrue(runner.connect_or_fallback(p0, p1))
            q, n_bytes = runner.replicate_sparse_spinors_ch1(sp, col_id=5)
            self.assertIsNone(q)
            self.assertEqual(n_bytes, len(pkt))
            import time
            for _ in range(50):
                if svc.received_ch1_blobs:
                    break
                time.sleep(0.01)
            decoded = svc.decode_last_ch1_sparse_spinors()
            self.assertIsNotNone(decoded)
            self.assertTrue(torch.allclose(decoded, rec, atol=1e-6))
            runner.close()
        finally:
            svc.stop()
            tori.close()

        # Asymmetric 2:1 shard balancer (9950X PCIe 4.0 vs 1950X PCIe 3.0)
        asym = AsymmetricClusterShardConfig()
        n1, n2 = asym.partition_motes(3_000)
        self.assertEqual((n1, n2), (2_000, 1_000))
        self.assertEqual(asym.selected_tile_format(), TILE_FORMAT_V2_FULL_NF4_86B)
        self.assertGreater(asym.node1_pcie_fraction, 0.65)

    def test_06_hypergrid_2k_minus_1_pascal_gray_pl_shear_and_dag_anchoring(self) -> None:
        gen = torch.Generator().manual_seed(20270102)
        self.assertEqual(Hypergrid2DAnchorSkeleton.bipartite_forest_saturation_limit(256, 256), 511)
        self.assertFalse(Hypergrid2DAnchorSkeleton.has_induced_v2_poset([(x, 0) for x in range(8)] + [(7, y) for y in range(1, 8)]))
        self.assertTrue(Hypergrid2DAnchorSkeleton.has_induced_v2_poset([(0, 0), (1, 0), (0, 1)]))

        r = torch.randn((256,), generator=gen, dtype=torch.float64)
        c = torch.randn((256,), generator=gen, dtype=torch.float64)
        full = r.unsqueeze(1) + c.unsqueeze(0)
        sk = Hypergrid2DAnchorSkeleton.from_full_grid(full)
        self.assertEqual(sk.anchor_count, 511)
        self.assertGreater(sk.compression_ratio, 128.0)
        self.assertLess(float((sk.recover_full_grid() - full).abs().max().item()), 1e-12)
        nov = sk.detect_v2_novelty(10, 20, full[10, 20] + 0.5, threshold=0.15)
        self.assertTrue(bool(nov["is_novel_v2"]))

        # Flat SU(2) depth-2 recovery
        g_r = torch.randn((8, 4), generator=gen, dtype=torch.float64)
        g_r = g_r / g_r.norm(dim=-1, keepdim=True)
        h_c = torch.randn((8, 4), generator=gen, dtype=torch.float64)
        h_c = h_c / h_c.norm(dim=-1, keepdim=True)
        sk_q = Hypergrid2DAnchorSkeleton(g_r, h_c)
        q_rec = sk_q.recover_su2_rotor(3, 5)
        self.assertAlmostEqual(float(q_rec.norm().item()), 1.0, places=12)

        # 3D pairwise factoring
        sk01 = Hypergrid2DAnchorSkeleton(torch.randn((16, 4), generator=gen), torch.randn((16, 4), generator=gen))
        sk12 = Hypergrid2DAnchorSkeleton(sk01.rowlast_col, torch.randn((16, 4), generator=gen))
        r3d = Hypergrid3DPairwiseAnchorRouter(sk01, sk12)
        self.assertEqual(r3d.anchor_count, 62)
        self.assertEqual(tuple(r3d.recover_pairwise(2, 5, 9).shape), (4,))

        # Pascal Lax Gray inverse, zero-shock 4D->8D neurogenesis stabilization & order sensitivity
        pinv = pascal_lax_gray_matrix(8, inverse=True)
        pmat = pascal_lax_gray_matrix(8, inverse=False)
        self.assertLess(float((pmat @ pinv - torch.eye(8, dtype=torch.float64)).abs().max().item()), 1e-12)
        y8 = torch.randn((8,), generator=gen, dtype=torch.float64)
        self.assertLess(float((pascal_lax_gray_unfuse(pascal_lax_gray_fuse(y8)) - y8).abs().max().item()), 1e-12)
        y8_pert = y8.clone()
        y8_pert[4:] = torch.randn((4,), generator=gen, dtype=torch.float64)
        self.assertEqual(float((pascal_lax_gray_unfuse(y8)[:4] - pascal_lax_gray_unfuse(y8_pert)[:4]).abs().max().item()), 0.0)
        self.assertGreater(float((pascal_lax_gray_unfuse(torch.tensor([1.0, 3.0])) - pascal_lax_gray_unfuse(torch.tensor([3.0, 1.0]))).norm().item()), 1.0)

        # Clamped lower-triangular PL shear bijection
        st = torch.tensor([[0.0, 0.0, 0.0], [0.35, 0.0, 0.0], [-0.22, 0.41, 0.0]], dtype=torch.float64)
        x_pl = torch.randn((256, 3), generator=gen, dtype=torch.float64) * 5.0
        y_pl = clamped_pl_lower_triangular_shear(x_pl, st, collar_r=2.0)
        xr_pl = clamped_pl_lower_triangular_unshear(y_pl, st, collar_r=2.0)
        self.assertLess(float((xr_pl - x_pl).abs().max().item()), 1e-12)

        # Source-positive DAG anchoring rejects floating unanchored components
        ok = validate_source_positive_dag_anchoring(["a", "b", "c"], [("a", "b"), ("b", "c")], root_anchors=["a"])
        self.assertEqual(ok["wavefront_layers"], [["a"], ["b"], ["c"]])
        with self.assertRaises(ZPDUnanchoredComponentError):
            validate_source_positive_dag_anchoring(
                ["a", "b", "float1", "float2"],
                [("a", "b"), ("float1", "float2")],
                root_anchors=["a"],
            )

    def test_07_live_five_rung_benchmark_and_86b_ram_configs(self) -> None:
        c128 = DualPCRamConfig.for_current_2pc_128gib_genomic_86b().sizing_report()
        self.assertTrue(bool(c128["fits_whole_brain_86_11b"]))
        self.assertLess(float(c128["split_warm_gib_required"]), 89.0)

        c192 = DualPCRamConfig.for_asymmetric_192gib_full_nf4_86b().sizing_report()
        self.assertEqual(c192["tile_format"], TILE_FORMAT_V2_FULL_NF4_86B)
        self.assertTrue(bool(c192["fits_whole_brain_86_11b"]))
        self.assertGreater(float(c192["split_warm_gib_required"]), 109.0)
        self.assertLess(float(c192["split_warm_gib_required"]), 129.0)

        csolo = DualPCRamConfig.for_solo_single_pc_128gib_86b().sizing_report()
        self.assertTrue(bool(csolo["fits_whole_brain_86_11b"]))
        self.assertEqual(csolo["live_capacity_neurons"], HUMAN_WHOLE_BRAIN_86_11B_NEURONS)

        res = run_five_rung_scale_benchmark(device="cpu", dma_iters=2, codec_batch_motes=8, step_iters=1)
        self.assertEqual(len(res["rungs"]), 5)
        self.assertTrue(bool(res["rungs"][3]["fits_current_2pc_128gib"]))
        self.assertFalse(bool(res["rungs"][4]["fits_current_2pc_128gib"]))
        self.assertTrue(bool(res["rungs"][4]["fits_overnight_192gib"]))
        self.assertTrue(bool(res["codecs"]["v2_1536b_tap_exact"]))
        self.assertGreater(float(res["codecs"]["nf3_spinor_cos"]), 0.985)
        txt = format_five_rung_report(res)
        self.assertIn(f"scale-bench v{__version__}", txt)
        self.assertIn("R4", txt)
        self.assertIn("R5", txt)

    def test_08_v10_red_team_regressions(self) -> None:
        # 1. sparse_zero_bias_linear 1D input (no silent zeroing!) + full-header CRC32 + NaN guard
        w_1d = torch.ones((3, 5), dtype=torch.float64)
        x_1d = torch.tensor([0.0, 2.0, 0.0, 4.0, 0.0], dtype=torch.float64)
        self.assertTrue(torch.allclose(sparse_zero_bias_linear(w_1d, x_1d), torch.full((3,), 6.0, dtype=torch.float64)))
        sp_ok = torch.zeros((16, 4), dtype=torch.float32)
        sp_ok[:9] = 1.0
        pkt_ok = pack_sparse_maybe_spinors(sp_ok, use_bf16=True)
        # Tamper header (magic/n_total/n_active) keeping body len 90 B identical -> MUST fail CRC32!
        import struct
        bad_hdr = struct.pack("<4sHHI", b"MSPF", 60000, 5, struct.unpack_from("<I", pkt_ok, 8)[0])
        with self.assertRaises(ValueError):
            unpack_sparse_maybe_spinors(bad_hdr + pkt_ok[12:])
        sp_nan = torch.zeros((4, 4))
        sp_nan[0, 0] = float("nan")
        with self.assertRaises(ValueError):
            pack_sparse_maybe_spinors(sp_nan)

        # 2. v3 _base_laminar_taps_cpu matches column_engine default + full 8-bit ahp_mask + no deadzone breach
        from mote.column_engine import default_laminar_nf4_taps_u32
        from mote.nf4 import unpack_mote_taps_nf4_u32

        t_def = default_laminar_nf4_taps_u32("cpu").unsqueeze(0)
        sc_def = torch.full((1, 8), 0.25, dtype=torch.float16)
        w_def = unpack_mote_taps_nf4_u32(t_def, sc_def)
        raw_v3 = pack_mote_batch_to_768b_v3(
            psi_bx256x4=torch.full((1, 256, 4), 0.25),
            area_id_b=torch.tensor([0], dtype=torch.int32),
            archetype_b=torch.tensor([0], dtype=torch.uint8),
            generation_b=torch.tensor([0], dtype=torch.int32),
            w_out_scale_b_fp16=torch.tensor([1.0], dtype=torch.float16),
            omega_bx256=torch.ones((1, 256)),
            weights_bx256x6=w_def,
            ahp_mask_b=torch.tensor([0xAB], dtype=torch.uint8),
            ternary_tau=0.05,
        )
        unp_v3 = unpack_mote_batch_from_768b_v3(raw_v3)
        self.assertEqual(int(unp_v3["ahp_mask"][0].item()), 0xAB)
        # Warps 6..7 (PV/SST/VIP) have exact 0.0 weight in default_laminar_nf4_taps_u32 -> small delta stays 0
        self.assertEqual(float(unp_v3["ternary_deltas"][0, 192:, :].abs().max().item()), 0.0)

        # 3. 6-bit cerebellum: zero runaway zone scale growth & interneuron preservation
        cb = MarrAlbus4ClawCerebellum(n_cells=4096, cerebellum_mode=CEREBELLUM_MODE_SPARSE_TERNARY_6BIT)
        sc_init = float(cb.zone_scales_fp16[0, 0].item())
        for _ in range(25):
            cb.adapt_climbing_error(torch.tensor([10]), torch.tensor([1.0]), torch.full((16,), 5.0), lr=1.0)
        self.assertEqual(float(cb.zone_scales_fp16[0, 0].item()), sc_init)
        # Interneuron nnz == 2 cell [0, 1, 1, 0] keeps both interneurons intact under Purkinje update
        c_in = encode_2sparse_4zone_6bit(torch.tensor([0, 1, 1, 0]))
        cb._write_6bit_codes(torch.tensor([7]), c_in.unsqueeze(0))
        cb.adapt_climbing_error(torch.tensor([7]), torch.tensor([1.0]), torch.full((16,), 5.0), lr=1.0)
        self.assertEqual(decode_2sparse_4zone_6bit(cb._read_6bit_codes(torch.tensor([7]))).tolist(), [[0, 1, 1, 0]])

        # 4. MultiTierSlabPager same-batch self-eviction & duplicate flush safety
        with tempfile.TemporaryDirectory(prefix="mote_v10_rt_pg_") as td:
            store = CoWMerkleCartridgeStore(td)
            pool = SparseMoteColumnPool(n_motes=4, device="cpu", tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY, max_awake=4)
            try:
                pg = MultiTierSlabPager(pool, max_virtual_motes=8, warm_ram_capacity_motes=8, cold_store=store)
                pg.allocate_virtual_motes(8)
                slots, _ = pg.prefetch_to_vram([0, 1, 2, 3], current_tick=0)
                self.assertEqual(len(set(slots)), 4)
                # Requesting [0, 4, 5, 6] MUST NOT evict gid=0 in the same batch!
                slots2, _ = pg.prefetch_to_vram([0, 4, 5, 6], current_tick=20)
                self.assertEqual(len(set(slots2)), 4)
                # Duplicate warm slot flush MUST NOT corrupt page_table_cold[-1]
                pg.awake_mode = False
                pg.flush_warm_range_to_cold_sleep([int(pg.page_table_warm[1].item()), int(pg.page_table_warm[1].item())])
                pg.awake_mode = True
                self.assertEqual(int(pg.page_table_cold[7].item()), -1)
            finally:
                pool.control_plane.close()

        # 5. Ozaki extreme scale + Lie preconditioner NaN/dead-channel/empty safety
        g_ext = ozaki_symmetric_bf16_gram(torch.eye(4) * 3.0e38)
        self.assertFalse(bool(torch.isnan(g_ext).any().item()))
        self.assertFalse(bool(torch.isnan(ozaki_symmetric_bf16_gram(torch.eye(4) * 1.0e-42)).any().item()))
        self.assertEqual(tuple(polar_express_ozaki_bf16(torch.eye(4), coeffs=()).shape), (4, 4))
        self.assertEqual(tuple(polar_express_ozaki_bf16(torch.empty((0, 4))).shape), (0, 4))
        prec = GramFreePrewhitenedLiePreconditioner(4, init_scale=0.5)
        self.assertEqual(tuple(prec.step(torch.empty((0, 4))).shape), (0, 4))
        prec.step(torch.full((8, 4), 1e20))
        self.assertTrue(bool(torch.isfinite(prec.p_bf16.float()).all().item()))

        # 6. Large Pascal Lax Gray (dim=40) block stability & >65,535 DAG anchoring
        z40 = torch.randn((40,), dtype=torch.float64)
        self.assertLess(float((pascal_lax_gray_unfuse(pascal_lax_gray_fuse(z40)) - z40).abs().max().item()), 1e-9)
        with self.assertRaises(ValueError):
            validate_source_positive_dag_anchoring(["a", "a", "b"], [("a", "b")])
        with self.assertRaises(ValueError):
            validate_source_positive_dag_anchoring([], [("ghost1", "ghost2")])

        # 7. Hypergrid 3D from_full_volume + bounds + Godement BF16 associativity
        vol = torch.randn((4, 1, 1), dtype=torch.float64) + torch.randn((1, 4, 1), dtype=torch.float64) + torch.randn((1, 1, 4), dtype=torch.float64)
        r3 = Hypergrid3DPairwiseAnchorRouter.from_full_volume(vol)
        self.assertLess(float((r3.recover_pairwise(2, 3, 1) - vol[2, 3, 1]).abs().item()), 1e-12)
        self.assertEqual(Hypergrid2DAnchorSkeleton.bipartite_forest_saturation_limit(0, 5), 0)
        q_bf = torch.randn((8, 4)).to(torch.bfloat16)
        self.assertLess(float(godement_su2_interchange_step(q_bf, q_bf, q_bf)["interchange_defect"]), 1e-12)


if __name__ == "__main__":
    unittest.main()
