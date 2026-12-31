# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Mote v1.3.0 — Adversarial Red-Team Fixes, Hardened Lean Audit & 40 Hz RTX 3090 Turbo Tests."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import torch

from mote import (
    CEREBELLUM_MODE_SPARSE_TERNARY_6BIT,
    TILE_FORMAT_V1,
    TILE_FORMAT_V2_POST_FP32,
    TILE_FORMAT_V3_GENOMIC_TERNARY,
    MarrAlbus4ClawCerebellum,
    MultiTierSlabPager,
    ToriMind,
    __version__,
    certify_productive_arbor_seed,
    compute_laminar_3d_vorticity_governor,
)
from mote.__main__ import build_parser, compute_dynamic_pool_motes
from mote.column_engine import SparseMoteColumnPool
from mote.full_audit import _audit_lean_lock, _strip_lean_comments
from mote.growth import GyrencephalicGrowthController
from mote.holon_store import CoWMerkleCartridgeStore
from mote.slab_pager import (
    pack_mote_batch_to_768b_v3,
    pack_mote_batch_to_1536b_v2,
    unpack_mote_batch_from_768b_v3,
    unpack_mote_batch_from_1536b_v2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestV13AdversarialAuditAnd40HzTurbo(unittest.TestCase):
    def test_01_version_and_gpu_d_omega_preservation_v2_v3(self) -> None:
        self.assertEqual(__version__, "1.3.1")
        devs = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
        for fmt, width in ((TILE_FORMAT_V2_POST_FP32, 1536), (TILE_FORMAT_V3_GENOMIC_TERNARY, 768)):
            for ds in devs:
                dev = torch.device(ds)
                gen = torch.Generator().manual_seed(1301)
                psi = torch.randn((1, 256, 4), generator=gen)
                psi = psi / psi.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                scales = torch.full((1, 8), 0.25, dtype=torch.float16)
                wo = torch.full((1,), 0.5, dtype=torch.float16)
                om = torch.linspace(0.6, 1.8, 256, dtype=torch.float32).unsqueeze(0)
                area = torch.tensor([3], dtype=torch.int32)
                arch = torch.tensor([1], dtype=torch.uint8)
                gen_id = torch.tensor([2], dtype=torch.int32)
                taps = torch.zeros((1, 256), dtype=torch.int32)
                if width == 1536:
                    row = pack_mote_batch_to_1536b_v2(
                        psi_bx256x4=psi,
                        scales_bx8_fp16=scales,
                        w_out_scale_b_fp16=wo,
                        omega_bx256=om,
                        area_id_b=area,
                        archetype_b=arch,
                        generation_b=gen_id,
                        nf4_taps_bx256_i32=taps,
                    )
                    unp = unpack_mote_batch_from_1536b_v2(row.to(dev))
                else:
                    row = pack_mote_batch_to_768b_v3(
                        psi_bx256x4=psi,
                        area_id_b=area,
                        archetype_b=arch,
                        generation_b=gen_id,
                        w_out_scale_b_fp16=wo,
                        omega_bx256=om,
                        scales_bx8_fp16=scales,
                        nf4_taps_bx256_i32=taps,
                    )
                    unp = unpack_mote_batch_from_768b_v3(row.to(dev))
                self.assertIn("d_omega_u8", unp)
                self.assertIn("nf4_domega_u32", unp)
                self.assertEqual(unp["nf4_domega_u32"].device.type, dev.type)
                self.assertGreater(int(((unp["nf4_domega_u32"] >> 24) & 0xFF).max().item()), 0)

                # Test MultiTierSlabPager.prefetch_to_vram preserves non-zero d_omega on device
                with tempfile.TemporaryDirectory() as td:
                    pool = SparseMoteColumnPool(n_motes=4, device=dev, tile_format=fmt, max_awake=4)
                    try:
                        store = CoWMerkleCartridgeStore(td)
                        pager = MultiTierSlabPager(
                            pool,
                            max_virtual_motes=8,
                            warm_ram_capacity_motes=4,
                            cold_store=store,
                            tile_format=fmt,
                        )
                        pager.warm_slab_u8[0, :width].copy_(row[0])
                        pager.warm_owner[0] = 5
                        pager.page_table_warm[5] = 0
                        if pager.is_v3_hybrid:
                            pager._warm_row_width_u8[0] = 1
                            pager.page_table_warm_width_u8[5] = 1
                        slots, deferred = pager.prefetch_to_vram([5], current_tick=1)
                        self.assertEqual(deferred, [])
                        vs = slots[0]
                        d_om_hi = (pool.nf4_domega_u32[vs] >> 24) & 0xFF
                        self.assertGreater(int(d_om_hi.max().item()), 0)
                        self.assertGreater(int(d_om_hi.amax().item() - d_om_hi.amin().item()), 100)
                    finally:
                        pool.control_plane.close()

                # Test GyrencephalicGrowthController.wake_mote preserves non-zero d_omega
                pool2 = SparseMoteColumnPool(n_motes=4, device=dev, tile_format=fmt, max_awake=4)
                try:
                    growth = GyrencephalicGrowthController(max_awake_motes=4)
                    growth.register_neonatal_seed(1)
                    growth.records[0].is_awake = False
                    growth._awake_count = 0
                    growth.quiescent_blobs[0] = row[0].numpy().tobytes()
                    ok = growth.wake_mote(
                        0,
                        psi_pool=pool2.psi_pool,
                        nf4_taps_u32=pool2.nf4_taps_u32,
                        scales_fp16=pool2.scales_fp16,
                        w_out_scale_fp16=pool2.w_out_scale_fp16,
                        omega_pool=pool2.omega_pool,
                        col_area_ids=pool2.col_area_ids,
                        col_archetypes=pool2.col_archetypes,
                        pool=pool2,
                    )
                    self.assertTrue(ok)
                    d_om_w = (pool2.nf4_domega_u32[0] >> 24) & 0xFF
                    self.assertGreater(int(d_om_w.max().item()), 0)
                    self.assertGreater(int(d_om_w.amax().item() - d_om_w.amin().item()), 100)
                finally:
                    pool2.control_plane.close()

    def test_02_dynamic_vram_2x_sizing_and_hr_daemon_tile_format(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["hr-daemon", "--tile-format", TILE_FORMAT_V3_GENOMIC_TERNARY])
        self.assertEqual(args.tile_format, TILE_FORMAT_V3_GENOMIC_TERNARY)
        if torch.cuda.is_available():
            m_v1 = compute_dynamic_pool_motes(device="cuda:0", reserve_gib=3.5, tile_format=TILE_FORMAT_V1)
            m_v3 = compute_dynamic_pool_motes(
                device="cuda:0", reserve_gib=3.5, tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY
            )
            self.assertGreaterEqual(m_v3, int(m_v1 * 1.9))

    def test_03_exact_checkv4_vorticity_and_zero_velocity_guard(self) -> None:
        gen = torch.Generator().manual_seed(2026)
        v = torch.randn((8, 3), generator=gen, dtype=torch.float64)
        om = torch.randn((8, 3), generator=gen, dtype=torch.float64)
        s_raw = torch.randn((8, 3, 3), generator=gen, dtype=torch.float64)
        rep = compute_laminar_3d_vorticity_governor(v, s_raw, om, viscous_nu=0.5)
        self.assertLess(rep.lamb_ellipse_residual, 1e-12)
        self.assertTrue(rep.krylov_chirality_bound_ok)

        # v == 0 with large strain S >> nu * Z MUST fail viscous_absorption_ok
        v_zero = torch.zeros((1, 3), dtype=torch.float64)
        om_unit = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
        s_big = torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 8.0]]], dtype=torch.float64)
        rep0 = compute_laminar_3d_vorticity_governor(v_zero, s_big, om_unit, viscous_nu=0.5)
        self.assertEqual(rep0.energy_e, 0.0)
        self.assertGreater(rep0.stretching_s, rep0.viscous_nu * rep0.enstrophy_z)
        self.assertFalse(rep0.viscous_absorption_ok)
        self.assertLess(rep0.recommended_damp_scale, 1.0)

    def test_04_recursive_cterm_ast_arbor_gate_in_step_lifecycle(self) -> None:
        self.assertEqual(certify_productive_arbor_seed(term_tokens=("S", "T", "T")).morphology, "dendritic")
        self.assertEqual(certify_productive_arbor_seed(term_tokens=(("S", "T"), "T")).morphology, "dendritic")
        self.assertEqual(certify_productive_arbor_seed(term_tokens=("T", ("T", "S"))).morphology, "non_productive")
        self.assertEqual(certify_productive_arbor_seed(term_tokens=("T", "T", "S")).morphology, "non_productive")
        self.assertEqual(certify_productive_arbor_seed(term_tokens=("S", "T", "n")).morphology, "axon")
        self.assertEqual(certify_productive_arbor_seed(term_tokens=("S", "T")).morphology, "spiral")

        # Verify GyrencephalicGrowthController blocks mitotic splits when arbor_seed_tokens is non_productive
        pool = SparseMoteColumnPool(n_motes=8, device="cpu", tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY, max_awake=8)
        try:
            growth = GyrencephalicGrowthController(
                max_awake_motes=8, err_threshold=0.1, lp_threshold=0.001, mature_age_ticks=0
            )
            growth.register_neonatal_seed(2)
            growth.records[0].err_ema_slow = 0.8
            growth.records[0].err_ema_fast = 0.3
            growth.arbor_seed_tokens = ("T", ("T", "S"))
            rep_blk = growth.step_lifecycle(
                active_ids=[0],
                pred_errors={0: 0.3},
                phi_means={0: 0.35},
                psi_pool=pool.psi_pool,
                nf4_taps_u32=pool.nf4_taps_u32,
                scales_fp16=pool.scales_fp16,
                w_out_scale_fp16=pool.w_out_scale_fp16,
                omega_pool=pool.omega_pool,
                col_area_ids=pool.col_area_ids,
                col_archetypes=pool.col_archetypes,
                pool=pool,
            )
            self.assertEqual(rep_blk.mitotic_splits, 0)
            self.assertIsNotNone(growth.last_arbor_certificate)
            self.assertEqual(growth.last_arbor_certificate.morphology, "non_productive")
        finally:
            pool.control_plane.close()

    def test_05_active_enable_full_puzzle_feedback(self) -> None:
        tori = ToriMind(
            pool_capacity_motes=256,
            device="cpu",
            tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY,
            enable_full_puzzle=True,
        )
        cb = MarrAlbus4ClawCerebellum(
            n_cells=4_096, cerebellum_mode=CEREBELLUM_MODE_SPARSE_TERNARY_6BIT, device="cpu"
        )
        tori.attach_cerebellum(cb)
        try:
            init_xy = tori._area_portrait_xy.clone()
            for _ in range(4):
                rep = tori.step_awake_tick(dt=0.025, cortical_inner_steps=2)
                self.assertTrue(math.isfinite(rep.witness_norm_sq))
            self.assertIsNotNone(tori._last_vorticity_report)
            self.assertIsNotNone(tori._last_okham_report)
            self.assertIsNotNone(tori._last_claustrum_cubature)
            self.assertIsNotNone(tori._last_cerebellum_out)
            self.assertFalse(torch.equal(tori._area_portrait_xy, init_xy))
            self.assertGreater(float(tori.control_plane.areal_cavities[1, 43, :4].abs().sum().item()), 0.0)
        finally:
            tori.close()

    def test_06_adversarial_lean_audit_blocks_escapes_and_meta_tamper(self) -> None:
        # String-escape comment bypass must NOT hide `sorry`
        esc = 'def s := "-- \\" /- "\n\ntheorem fake : True := by sorry\n'
        self.assertIn("sorry", _strip_lean_comments(esc))

        real_dir = REPO_ROOT / "lean" / "MoteInvariants"
        real_audit = _audit_lean_lock(real_dir, check_axioms=True)
        self.assertTrue(real_audit["ok"], f"real lean audit failed: {real_audit}")
        self.assertEqual(real_audit["audited_theorems"], 72)

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            for name in ("SPEC_LOCK.json", "lakefile.lean", "lean-toolchain"):
                shutil.copy2(real_dir / name, tmp / name)
            lock = json.loads((tmp / "SPEC_LOCK.json").read_text(encoding="utf-8"))
            for fn in lock["files"].keys():
                shutil.copy2(real_dir / fn, tmp / fn)

            # Tamper lakefile.lean -> meta_files SHA mismatch must fail closed
            (tmp / "lakefile.lean").write_text(
                (tmp / "lakefile.lean").read_text(encoding="utf-8") + "\n-- tamper\n",
                encoding="utf-8",
            )
            bad_meta = _audit_lean_lock(tmp, check_axioms=False)
            self.assertFalse(bad_meta["ok"])
            self.assertIn("lakefile.lean", bad_meta["hash_mismatches"])

            # Restore lakefile and test banned token (`opaque`) even if SHA matches
            shutil.copy2(real_dir / "lakefile.lean", tmp / "lakefile.lean")
            first_fn = sorted(lock["files"].keys())[0]
            bad_src = (tmp / first_fn).read_text(encoding="utf-8") + "\nopaque evil : Nat := 0\n"
            (tmp / first_fn).write_text(bad_src, encoding="utf-8")
            lock["files"][first_fn] = hashlib.sha256(bad_src.encode("utf-8")).hexdigest()
            (tmp / "SPEC_LOCK.json").write_text(json.dumps(lock), encoding="utf-8")
            bad_tok = _audit_lean_lock(tmp, check_axioms=False)
            self.assertFalse(bad_tok["ok"])
            self.assertTrue(any("opaque" in h for h in bad_tok["banned_hits"]))

    def test_07_live_40hz_turbo_latency_budget(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable for live 40 Hz RTX 3090 turbo check")
        for full_puz in (False, True):
            tori = ToriMind(
                pool_capacity_motes=512,
                device="cuda:0",
                tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY,
                enable_full_puzzle=full_puz,
            )
            if full_puz:
                cb = MarrAlbus4ClawCerebellum(
                    n_cells=65_536,
                    cerebellum_mode=CEREBELLUM_MODE_SPARSE_TERNARY_6BIT,
                    device="cuda:0",
                )
                tori.attach_cerebellum(cb)
            try:
                for _ in range(4):
                    tori.step_awake_tick(dt=0.025, cortical_inner_steps=2)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                n_it = 16
                for _ in range(n_it):
                    tori.step_awake_tick(dt=0.025, cortical_inner_steps=2)
                torch.cuda.synchronize()
                ms_per_tick = (time.perf_counter() - t0) * 1000.0 / n_it
                self.assertLess(
                    ms_per_tick,
                    10.0,
                    f"ToriMind full_puzzle={full_puz} too slow: {ms_per_tick:.3f} ms/tick",
                )
            finally:
                tori.close()

    def test_09_gate1_mixed_warm_cold_full_warm_prefetch_burst_atomicity(self) -> None:
        """Mixed [warm, cold1, cold2] burst against full VRAM & full non-cold warm RAM stays bijective."""
        import tempfile
        from mote.column_spec import TILE_FORMAT_V3_HYBRID_PFC_NF4
        from mote.slab_pager import MultiTierSlabPager
        from mote.tori import ToriSeedConfig

        with tempfile.TemporaryDirectory() as td:
            tori = ToriMind(
                cfg=ToriSeedConfig(initial_motes=4),
                pool_capacity_motes=4,
                device="cpu",
                store_dir=td,
                tile_format=TILE_FORMAT_V3_HYBRID_PFC_NF4,
            )
            pager = MultiTierSlabPager(
                tori.pool,
                max_virtual_motes=12,
                warm_ram_capacity_motes=4,
                cold_store=tori.store,
                min_dwell_ticks=1,
                tile_format=TILE_FORMAT_V3_HYBRID_PFC_NF4,
            )
            tori.attach_slab_pager(pager)
            try:
                # Allocate 4 warm-only motes (GIDs 4..7): warm RAM is now 4/4 full & non-cold-backed.
                pager.allocate_virtual_motes(4)
                # Flush GIDs 4 and 5 to cold so we have 2 cold-only motes and 2 non-cold warm motes.
                ws4 = int(pager.page_table_warm[4].item())
                ws5 = int(pager.page_table_warm[5].item())
                pager.awake_mode = False
                pager.flush_warm_range_to_cold_sleep([ws4, ws5])
                pager.awake_mode = True
                # Fill those 2 freed warm slots with 2 new non-cold warm motes (GIDs 8, 9):
                # Now VRAM=4/4 (0..3), warm=4/4 non-cold (6..9), cold=2 (4, 5).
                pager.allocate_virtual_motes(2)

                # Mixed burst [warm=6, cold1=4, cold2=5]: warm=6 swaps in cleanly, cold1/cold2 defer safely.
                slots, deferred = pager.prefetch_to_vram(
                    [6, 4, 5], current_tick=10, overlay=tori.overlay, router=tori.router
                )
                self.assertEqual(len(slots), 1)
                self.assertEqual(set(deferred), {4, 5})

                v_tbl = pager.page_table_vram.detach().cpu().tolist()
                v_own = pager.vram_owner.detach().cpu().tolist()
                for gid, s in enumerate(v_tbl):
                    if int(s) >= 0:
                        self.assertEqual(int(v_own[int(s)]), gid)
                for s, own in enumerate(v_own):
                    if int(own) >= 0:
                        self.assertEqual(int(v_tbl[int(own)]), s)
                        self.assertNotIn(s, pager._free_vram_stack)
                w_tbl = pager.page_table_warm.detach().cpu().tolist()
                w_own = pager.warm_owner.detach().cpu().tolist()
                for gid, ws in enumerate(w_tbl):
                    if int(ws) >= 0:
                        self.assertEqual(int(w_own[int(ws)]), gid)
                for ws, own in enumerate(w_own):
                    if int(own) >= 0:
                        self.assertEqual(int(w_tbl[int(own)]), ws)
                        self.assertNotIn(ws, pager._free_warm_stack)
            finally:
                tori.close()


if __name__ == "__main__":
    unittest.main()
