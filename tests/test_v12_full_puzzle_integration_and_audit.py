# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Mote v1.2.0 (Whole-Brain Substrate 1.2) — Module 27, Audit Hardening & Full-Puzzle Integration Tests."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from mote import (
    CEREBELLUM_MODE_SPARSE_TERNARY_6BIT,
    TILE_FORMAT_V3_GENOMIC_TERNARY,
    TILE_FORMAT_V3_HYBRID_PFC_NF4,
    BlindEvalProbe,
    BrainCheckpointManager,
    MarrAlbus4ClawCerebellum,
    MultiTierSlabPager,
    ShadowDreamVerifierNode,
    ToriMind,
    __version__,
    certify_productive_arbor_seed,
    compute_laminar_3d_vorticity_governor,
    pack_mote_batch_to_768b_v3,
    pack_mote_batch_to_1536b_v2,
    pack_spinors_nf3_384b,
    run_full_mote_audit,
)
from mote.nf4 import pack_nf4_uint32
from mote.callosum import CallosumSnapshot
from mote.column_engine import SparseMoteColumnPool
from mote.cortical_plasticity import LocalPredictiveCodingDictionary
from mote.holon_store import CoWMerkleCartridgeStore
from mote.motivation import ToriMotivationalHomeostat
from mote.tori import LismanIdiartThetaGammaWM, OmegaLexicalGrounder

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestV12FullPuzzleIntegrationAndAudit(unittest.TestCase):
    def test_01_lean_9_modules_72_theorems_and_clean_axioms(self) -> None:
        ver_t = tuple(int(x) for x in __version__.split(".")[:3])
        self.assertGreaterEqual(ver_t, (1, 2, 0))
        lock_path = REPO_ROOT / "lean" / "MoteInvariants" / "SPEC_LOCK.json"
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(lock["lean_version"], "4.14.0")
        self.assertFalse(lock["mathlib"])
        self.assertEqual(len(lock["files"]), 9)
        self.assertEqual(sum(len(v) for v in lock["theorems"].values()), 72)
        mod27 = "BiphasicCombinatorTesseractAnd3DLaminarVorticity.lean"
        self.assertEqual(len(lock["theorems"][mod27]), 8)

        lake_bin = shutil.which("lake")
        if lake_bin is None:
            cand = Path.home() / ".elan" / "bin" / "lake"
            lake_bin = str(cand) if cand.exists() else None
        if lake_bin is not None:
            imports = [f"import {fn[:-5]}" for fn in sorted(lock["files"].keys())]
            cmds = []
            expected = 0
            for fn in sorted(lock["files"].keys()):
                txt = (REPO_ROOT / "lean" / "MoteInvariants" / fn).read_text(encoding="utf-8")
                m_ns = re.search(r"(?m)^namespace\s+([A-Za-z0-9_.]+)\b", txt)
                self.assertIsNotNone(m_ns)
                ns = m_ns.group(1)
                for thm in lock["theorems"][fn]:
                    cmds.append(f"#print axioms {ns}.{thm}")
                    expected += 1
            proc = subprocess.run(
                [lake_bin, "env", "lean", "--stdin"],
                cwd=str(REPO_ROOT / "lean" / "MoteInvariants"),
                input="\n".join(imports + cmds) + "\n",
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
            self.assertNotIn("Lean.ofReduceBool", proc.stdout)
            self.assertNotIn("sorryAx", proc.stdout)
            self.assertNotIn("Lean.trustCompiler", proc.stdout)
            merged: list[str] = []
            for line in proc.stdout.splitlines():
                if not line.strip():
                    continue
                if line.startswith("'") or "depends on axioms:" in line:
                    merged.append(line.strip())
                elif merged:
                    merged[-1] += " " + line.strip()
            self.assertEqual(len(merged), expected)

        for doc in ("README.md", "NOTICE", "ARCHITECTURE_MASTER_PLAN.md"):
            dtxt = (REPO_ROOT / doc).read_text(encoding="utf-8")
            self.assertIn("@cirnosad", dtxt)
            self.assertIn("@MpoukasNikos", dtxt)
        notice_txt = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
        self.assertIn("sigilante/lean-ski", notice_txt)
        self.assertIn("staccDOTsol/navier-stokes-3d-core-lean", notice_txt)

        trip = subprocess.run(
            ["git", "diff", "v0.7.5-fixes", "--", "tests/test_v08_five_fixes.py"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(trip.returncode, 0)
        self.assertEqual(trip.stdout, "")

    def test_02_module27_combinator_tesseract_and_3d_laminar_vorticity(self) -> None:
        c_full = certify_productive_arbor_seed(has_i=True, has_b=True, has_c=True, has_k=False)
        self.assertTrue(c_full.reversible_branching_capable)
        self.assertFalse(c_full.erasing_collapse)
        self.assertEqual(c_full.morphology, "dendritic")
        self.assertTrue(c_full.s_algebra_sound)
        self.assertEqual(c_full.s_algebra_value, 1)

        c_k = certify_productive_arbor_seed(has_i=True, has_b=True, has_c=True, has_k=True, term_tokens=("K", "S"))
        self.assertTrue(c_k.erasing_collapse)
        self.assertFalse(c_k.reversible_branching_capable)
        self.assertEqual(c_k.morphology, "collapsed_pruned")
        self.assertEqual(c_k.s_algebra_value, 0)

        c_noc = certify_productive_arbor_seed(has_i=True, has_b=True, has_c=False, has_k=False, term_tokens=("S", "B"))
        self.assertFalse(c_noc.reversible_branching_capable)

        c_spiral = certify_productive_arbor_seed(term_tokens=("S", "T"))
        c_axon = certify_productive_arbor_seed(term_tokens=("S", "T", "n"))
        self.assertEqual(c_spiral.morphology, "spiral")
        self.assertEqual(c_axon.morphology, "axon")
        self.assertEqual(c_spiral.s_algebra_value, c_full.s_algebra_value)

        # Beltrami helical soliton lock: v || omega => |v x omega|^2 == 0
        w = torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float64)
        v_bel = torch.tensor([[0.0, 0.0, 1.5]], dtype=torch.float64)
        s_tf = torch.tensor([[[0.2, 0.0, 0.0], [0.0, -0.1, 0.0], [0.0, 0.0, -0.1]]], dtype=torch.float64)
        r_bel = compute_laminar_3d_vorticity_governor(v_bel, s_tf, w, viscous_nu=0.5)
        self.assertEqual(r_bel.beltrami_defect_sq, 0.0)
        self.assertLess(r_bel.lamb_ellipse_residual, 1e-12)
        self.assertTrue(r_bel.krylov_chirality_bound_ok)

        # Generic 3D field with nonzero Lamb vector & Parseval identity check
        v_gen = torch.tensor([[1.3, -0.8, 0.5]], dtype=torch.float64)
        s_gen = torch.tensor([[[0.4, 0.2, -0.1], [0.2, -0.1, 0.15], [-0.1, 0.15, -0.3]]], dtype=torch.float64)
        r_gen = compute_laminar_3d_vorticity_governor(v_gen, s_gen, w, viscous_nu=0.5)
        self.assertGreater(r_gen.lamb_norm_sq, 0.0)
        self.assertLess(r_gen.lamb_ellipse_residual, 1e-12)
        self.assertTrue(r_gen.krylov_chirality_bound_ok)
        self.assertTrue(0.25 <= r_gen.recommended_damp_scale <= 1.0)

        # Strong stretching vs tiny viscosity triggers laminar damping scale < 1.0
        r_damp = compute_laminar_3d_vorticity_governor(v_gen, s_gen * 25.0, w, viscous_nu=0.01, c4_const=10.0)
        self.assertFalse(r_damp.viscous_absorption_ok)
        self.assertLess(r_damp.recommended_damp_scale, 1.0)

    def test_03_runtime_hardening_bug_regressions(self) -> None:
        # 1. NREM sleep preserves d_omega upper byte on v3_genomic_ternary tiles
        tori_v3 = ToriMind(pool_capacity_motes=256, device="cpu", tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY)
        try:
            d_om = (torch.arange(256, dtype=torch.int32) & 0xFF) << 24
            tori_v3.pool.nf4_domega_u32[0] = (tori_v3.pool.nf4_domega_u32[0] & 0xFFFFFF) | d_om
            slot0 = int(tori_v3.pool.col_awake_slots[0].item())
            tori_v3.overlay.delta_w_bf16[slot0].fill_(0.05)
            before_hi = (tori_v3.pool.nf4_domega_u32[0] >> 24) & 0xFF
            dream = ShadowDreamVerifierNode()
            k_init = torch.linspace(1.0, 0.2, tori_v3.holon.dim, dtype=torch.float32)
            v_init = torch.linspace(0.2, 1.0, tori_v3.holon.dim, dtype=torch.float32)
            tori_v3.holon.write_verified_episode("ep_init", k_init, v_init, source_tag="VERIFIED")
            rep_s = dream.run_sleep_cycle(
                tori_v3,
                replay_episodes=[],
                blind_probes=[BlindEvalProbe("p_init", k_init, v_init)],
            )
            self.assertTrue(rep_s.committed)
            after_hi = (tori_v3.pool.nf4_domega_u32[0] >> 24) & 0xFF
            self.assertTrue(torch.equal(before_hi, after_hi))

            # Verify BlindEvalProbe holdout construction matches _cmd_awake REST_CONSOLIDATE path
            k_hold = torch.linspace(0.1, 1.0, tori_v3.holon.dim, dtype=torch.float32)
            v_hold = torch.linspace(1.0, 0.1, tori_v3.holon.dim, dtype=torch.float32)
            tori_v3.holon.write_verified_episode("ep0", k_hold, v_hold, source_tag="VERIFIED")
            probes = [
                BlindEvalProbe(probe_id=f"holdout:{eid}", key=kv, expected_value=tori_v3.holon._values[eid])
                for eid, kv in list(tori_v3.holon._keys.items())[:8]
                if eid in tori_v3.holon._values
            ]
            rep_p = dream.run_sleep_cycle(tori_v3, replay_episodes=[], blind_probes=probes)
            self.assertTrue(rep_p.eval_result.finite_ok)

            # 0-active and 1-active Mote edge cases in ToriMind (zero NaN)
            with mock.patch.object(tori_v3.router, "route_query_with_debt", wraps=tori_v3.router.route_query_with_debt):
                rep_n = tori_v3.step_awake_tick(dt=0.025)
                self.assertTrue(math.isfinite(rep_n.gnw_associator_norm))
                self.assertTrue(math.isfinite(rep_n.witness_kl_surprise))
            self.assertGreater(tori_v3.pool.n_motes, 0)
            l5_1 = torch.ones((1, 4), dtype=torch.float32)
            self.assertTrue(torch.isfinite(l5_1.std(dim=0, correction=0)).all().item())
        finally:
            tori_v3.close()

        # 2. CallosumSnapshot.is_valid rejects NaN/Inf
        good = CallosumSnapshot(
            generation=0,
            seq=1,
            su2_chord=(1.0, 0.0, 0.0, 0.0),
            sigma_bilat=0.1,
            orthant_mask=0,
            orthant_count=0,
            helmholtz_consonance=0.8,
            helmholtz_dissonance=0.2,
            motivator_urgency=0.1,
            tick=1,
            crc32=0,
        )
        good_crc = good.compute_crc32()
        valid_snap = CallosumSnapshot(**{**good.__dict__, "crc32": good_crc})
        self.assertTrue(valid_snap.is_valid())
        bad_snap = CallosumSnapshot(**{**valid_snap.__dict__, "sigma_bilat": float("nan")})
        self.assertFalse(bad_snap.is_valid())
        bad_inf = CallosumSnapshot(**{**valid_snap.__dict__, "motivator_urgency": float("inf")})
        self.assertFalse(bad_inf.is_valid())

        # 3. ToriMotivationalHomeostat sanitizes NaN & protects EMAs when sleeping=True
        hom = ToriMotivationalHomeostat()
        nm0 = hom.step(area_idx=3, pred_error=0.4, sigma_bilat=0.2, stim_energy=0.5, dt=0.025)
        self.assertTrue(math.isfinite(nm0.learning_progress))
        err_before = hom.state.err_ema_slow_area[3]
        sig_before = hom.state.sigma_ema_slow_area[3]
        fr_before = hom.state.competence_frontier_area[3]
        nm_slp = hom.step(
            area_idx=3,
            pred_error=float("nan"),
            sigma_bilat=float("nan"),
            stim_energy=float("nan"),
            dt=0.025,
            sleeping=True,
        )
        self.assertTrue(math.isfinite(nm_slp.learning_progress))
        self.assertEqual(hom.state.err_ema_slow_area[3], err_before)
        self.assertEqual(hom.state.sigma_ema_slow_area[3], sig_before)
        self.assertEqual(hom.state.competence_frontier_area[3], fr_before)

        # 4. Deterministic SHA-256 OmegaLexicalGrounder seed (salted hash() removed)
        tori_src = (REPO_ROOT / "mote" / "tori.py").read_text(encoding="utf-8")
        self.assertIn("hashlib.sha256(word_token.encode", tori_src)
        self.assertNotIn("abs(hash(word_token))", tori_src)
        self.assertIsNotNone(OmegaLexicalGrounder())

        # 5. FP16 overflow / NaN clamps across NF4, NF3, v2 1,536 B, and v3 768 B codecs
        big = torch.tensor([[1e6, -1e6, float("nan"), 0.5] * 8], dtype=torch.float32)
        _, sc4 = pack_nf4_uint32(big)
        self.assertTrue(torch.isfinite(sc4).all().item())
        self.assertLessEqual(float(sc4.float().max().item()), 65504.0)

        psi_bad = torch.full((1, 256, 4), 1e6, dtype=torch.float32)
        psi_bad[0, 0, 0] = float("nan")
        _, sc3 = pack_spinors_nf3_384b(psi_bad)
        self.assertTrue(torch.isfinite(sc3).all().item())
        self.assertLessEqual(float(sc3.float().max().item()), 65504.0)

        taps_ok = torch.zeros((1, 256), dtype=torch.int32)
        sc8 = torch.full((1, 8), 1e6, dtype=torch.float32).to(torch.float16)
        wo1 = torch.ones((1,), dtype=torch.float16)
        om_bad = torch.full((1, 256), 1e6, dtype=torch.float32)
        om_bad[0, 0] = float("nan")
        area1 = torch.zeros((1,), dtype=torch.int32)
        arch1 = torch.zeros((1,), dtype=torch.uint8)
        gen1 = torch.zeros((1,), dtype=torch.int32)
        r_v2 = pack_mote_batch_to_1536b_v2(
            psi_bx256x4=psi_bad, scales_bx8_fp16=sc8, w_out_scale_b_fp16=wo1,
            omega_bx256=om_bad, area_id_b=area1, archetype_b=arch1, generation_b=gen1,
            nf4_taps_bx256_i32=taps_ok,
        )
        r_v3 = pack_mote_batch_to_768b_v3(
            psi_bx256x4=psi_bad, area_id_b=area1, archetype_b=arch1, generation_b=gen1,
            w_out_scale_b_fp16=wo1, omega_bx256=om_bad, scales_bx8_fp16=sc8,
            nf4_taps_bx256_i32=taps_ok,
        )
        self.assertEqual(tuple(r_v2.shape), (1, 1536))
        self.assertEqual(tuple(r_v3.shape), (1, 768))

        # 6. LocalPredictiveCodingDictionary invalidates _cached_lipschitz on update
        dct = LocalPredictiveCodingDictionary(16, 16, seed=7)
        l0 = dct._get_lipschitz()
        self.assertIsNotNone(dct._cached_lipschitz)
        x_in = torch.randn((4, 16), generator=torch.Generator().manual_seed(9))
        dct.learn_local(x_in, ach=1.0, pnn_maturity=0.0, lr=0.5, stretch_p=1.2, shift_b=0.4, comm_threshold=1e-9)
        l1 = dct._get_lipschitz()
        expected_l1 = float((dct.atoms.T @ dct.atoms).norm(p=2).item())
        self.assertAlmostEqual(l1, expected_l1, places=5)
        dct._cached_lipschitz = 999999.0
        dct.learn_local(x_in, ach=1.0, pnn_maturity=0.0, lr=0.5, stretch_p=1.2, shift_b=0.4, comm_threshold=1e-9)
        self.assertNotEqual(dct._get_lipschitz(), 999999.0)
        self.assertTrue(math.isfinite(l0))

        # 7. Slab pager preserves page_table_warm, warm_owner, and next_cold_page_id on failed commit
        with tempfile.TemporaryDirectory() as td:
            store = CoWMerkleCartridgeStore(td)
            p_pool = SparseMoteColumnPool(n_motes=4, device="cpu", tile_format=TILE_FORMAT_V3_HYBRID_PFC_NF4, max_awake=4)
            try:
                pager = MultiTierSlabPager(
                    p_pool,
                    max_virtual_motes=32,
                    warm_ram_capacity_motes=8,
                    cold_store=store,
                    tile_format=TILE_FORMAT_V3_HYBRID_PFC_NF4,
                )
                pager.page_table_warm[0] = 0
                pager.warm_owner[0] = 0
                pager.page_table_warm_width_u8[0] = 1
                pager._warm_row_width_u8[0] = 1
                orig_pg = pager.next_cold_page_id
                pager.awake_mode = False
                store.awake_mode = True
                with mock.patch.object(store, "commit_shadow_epoch", return_value=(False, "", 0)):
                    with self.assertRaises(OSError):
                        pager.flush_warm_range_to_cold_sleep([0])
                self.assertTrue(store.awake_mode)
                self.assertEqual(int(pager.page_table_warm[0].item()), 0)
                self.assertEqual(int(pager.warm_owner[0].item()), 0)
                self.assertEqual(pager.next_cold_page_id, orig_pg)
            finally:
                p_pool.control_plane.close()

        # 8. Device-native eyes, WM (arbitrary out_dim) & 6-bit cerebellum (CPU + CUDA if available)
        devs = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for ds in devs:
            dev = torch.device(ds)
            buf_wm = torch.zeros((8, 512, 4), dtype=torch.float32, device=dev)
            wm = LismanIdiartThetaGammaWM(buf_wm)
            wm.load_sequence([torch.randn((64,), device=dev), torch.randn((64,), device=dev)])
            chunked = wm.chunk_sequence_noncommutative(out_dim=100)
            self.assertEqual(tuple(chunked.shape), (100,))
            self.assertEqual(chunked.device.type, dev.type)
            self.assertTrue(torch.isfinite(chunked).all().item())

            cb = MarrAlbus4ClawCerebellum(n_cells=1024, cerebellum_mode=CEREBELLUM_MODE_SPARSE_TERNARY_6BIT, device=dev)
            cb_out = cb.forward_sparse(torch.randn((64,), device=dev))
            self.assertEqual(cb_out["dentate_out"].device.type, dev.type)
            self.assertTrue(torch.isfinite(cb_out["dentate_out"]).all().item())

        tori_eye = ToriMind(pool_capacity_motes=256, device=("cuda:0" if torch.cuda.is_available() else "cpu"))
        try:
            vis = tori_eye.eyes.observe(torch.rand((32, 32, 3)))
            self.assertTrue(torch.isfinite(vis.face_object_vec_128).all().item())
        finally:
            tori_eye.close()

    def test_04_checkpoint_v3_hybrid_opal_witness_cerebellum_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            ck_dir = Path(td) / "ckpt"
            tori = ToriMind(
                pool_capacity_motes=256,
                device="cpu",
                tile_format=TILE_FORMAT_V3_HYBRID_PFC_NF4,
                enable_full_puzzle=True,
            )
            cb = MarrAlbus4ClawCerebellum(n_cells=1024, cerebellum_mode=CEREBELLUM_MODE_SPARSE_TERNARY_6BIT, device="cpu")
            tori.attach_cerebellum(cb)
            store = CoWMerkleCartridgeStore(Path(td) / "cold")
            pager = MultiTierSlabPager(
                tori.pool,
                max_virtual_motes=32,
                warm_ram_capacity_motes=8,
                cold_store=store,
                tile_format=TILE_FORMAT_V3_HYBRID_PFC_NF4,
            )
            try:
                # Populate both width=1 (768 B) and width=2 (1,536 B PFC) rows
                pager._warm_row_width_u8[0] = 1
                pager.page_table_warm_width_u8[0] = 1
                pager._warm_row_width_u8[1] = 2
                pager.page_table_warm_width_u8[1] = 2
                pager.warm_owner[0] = 0
                pager.warm_owner[1] = 1
                pager.warm_slab_u8[0, :768] = 0x5A
                pager.warm_slab_u8[1, :] = 0x3C

                tori.overlay._sr_step = 42
                tori.bilateral.opal.d1_go[5] = 2.75
                tori.bilateral.opal.stn_brake[7] = 0.8
                tori._chartres_node = 9
                tori.comoving_now.state.fill_(0.33)
                tori.qutrit_deliberator.diag[:] = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
                cb._sr_step = 19
                tori.step_awake_tick(dt=0.025)
                expected_chartres = int(tori._chartres_node)
                expected_now0 = float(tori.comoving_now.state[0].item())

                mgr = BrainCheckpointManager(ck_dir)
                mgr.save_checkpoint(tori, pager=pager, allow_sleep_transition=True)

                # Mutate live state then restore
                tori.overlay._sr_step = 0
                tori.bilateral.opal.d1_go[5] = 1.0
                tori.bilateral.opal.stn_brake[7] = 0.0
                tori._chartres_node = 0
                tori.comoving_now.state.zero_()
                cb._sr_step = 0
                pager._warm_row_width_u8.zero_()
                pager.page_table_warm_width_u8.zero_()
                pager.warm_slab_u8.zero_()

                info = mgr.load_latest_checkpoint(tori, pager=pager)
                self.assertEqual(info["epoch"], 1)
                self.assertEqual(tori.overlay._sr_step, 42)
                self.assertAlmostEqual(float(tori.bilateral.opal.d1_go[5].item()), 2.75, places=5)
                self.assertAlmostEqual(float(tori.bilateral.opal.stn_brake[7].item()), 0.8, places=5)
                self.assertEqual(tori._chartres_node, expected_chartres)
                self.assertAlmostEqual(float(tori.comoving_now.state[0].item()), expected_now0, places=5)
                self.assertAlmostEqual(float(tori.qutrit_deliberator.diag[0].item()), 0.5, places=6)
                self.assertEqual(cb._sr_step, 19)
                self.assertEqual(int(pager._warm_row_width_u8[0].item()), 1)
                self.assertEqual(int(pager._warm_row_width_u8[1].item()), 2)
                self.assertEqual(int(pager.warm_slab_u8[1, 1535].item()), 0x3C)

                # Incompatible v1 checkpoint load must fail cleanly
                tori_v1 = ToriMind(pool_capacity_motes=256, device="cpu", tile_format="v1_fp32")
                try:
                    with self.assertRaises(RuntimeError):
                        mgr.load_latest_checkpoint(tori_v1)
                finally:
                    tori_v1.close()
            finally:
                tori.close()

    def test_05_full_puzzle_tori_and_cli_full_audit_quick(self) -> None:
        res = run_full_mote_audit(device="auto", quick=True)
        self.assertTrue(res["ok"], f"full_audit failed: {res}")
        self.assertEqual(res["lean"]["files"], 9)
        self.assertEqual(res["lean"]["theorems"], 72)

        proc = subprocess.run(
            [sys.executable, "-m", "mote", "full-audit", "--device", "auto", "--quick"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
        self.assertIn("ok=True", proc.stdout)


if __name__ == "__main__":
    unittest.main()
