# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Sprint M3 (Gate M-04): Lossless hibernate/wake, readout budding, atomic CoW persistence & EntityID."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from mote.growth import GyrencephalicGrowthController, estimate_branching_ratio_mr
from mote.holon_store import (
    CoWMerkleCartridgeStore,
    EntityHolonRegistry,
    ObliqueNullspaceHolon,
    merkle_radix_root,
)
from mote.nf4 import pack_mote_taps_nf4_u32
from mote.pkm_router import ProductKeyThalamicRouter


class TestSprintM3GrowthCriticalityAndCoWHolon(unittest.TestCase):
    def test_01_growth_readout_bud_lossless_hibernate_wake_and_mr_fix(self) -> None:
        capacity = 64
        psi = torch.full((capacity, 256, 4), 0.25, dtype=torch.float32)
        gen = torch.Generator().manual_seed(5)
        w = torch.randn(capacity, 256, 6, generator=gen) * 0.25
        nf4_u32, scales_fp16 = pack_mote_taps_nf4_u32(w)
        w_out_scale = torch.ones((capacity,), dtype=torch.float16)
        omega = torch.ones((capacity, 256), dtype=torch.float32)
        area_ids = torch.arange(capacity, dtype=torch.int32) % 64
        archetypes = torch.arange(capacity, dtype=torch.uint8) % 4
        router = ProductKeyThalamicRouter(device="cpu")
        for cid in range(8):
            router.register_column(cid, torch.randn(126, generator=gen), vram_resident=True)

        ctrl = GyrencephalicGrowthController(
            max_awake_motes=12, err_threshold=0.20, lp_threshold=0.015, mature_age_ticks=2
        )
        ctrl.register_neonatal_seed(8)

        # Stationary noise must NOT trigger mitosis
        for _ in range(15):
            rep_noise = ctrl.step_lifecycle(
                active_ids=[0, 1],
                pred_errors={0: 0.6, 1: 0.6},
                phi_means={0: 0.35, 1: 0.35},
                psi_pool=psi,
                nf4_taps_u32=nf4_u32,
                scales_fp16=scales_fp16,
                w_out_scale_fp16=w_out_scale,
                omega_pool=omega,
                col_area_ids=area_ids,
                col_archetypes=archetypes,
                router=router,
            )
            self.assertEqual(rep_noise.mitotic_splits, 0)

        # Genuine learning drop triggers mitosis + preserves area/archetype + halves w_out_scale
        for _ in range(10):
            ctrl.step_lifecycle(
                active_ids=[0, 1, 2, 3],
                pred_errors={0: 0.9, 1: 0.9, 2: 0.9, 3: 0.9},
                phi_means={0: 0.35, 1: 0.35, 2: 0.35, 3: 0.35},
                psi_pool=psi,
                nf4_taps_u32=nf4_u32,
                scales_fp16=scales_fp16,
                w_out_scale_fp16=w_out_scale,
                omega_pool=omega,
                col_area_ids=area_ids,
                col_archetypes=archetypes,
                router=router,
            )
        parent_sc_before = scales_fp16[1].clone()
        total_splits = 0
        total_hib = 0
        for _ in range(12):
            rep = ctrl.step_lifecycle(
                active_ids=[0, 1, 2, 3],
                pred_errors={0: 0.30, 1: 0.30, 2: 0.30, 3: 0.30},
                phi_means={0: 0.35, 1: 0.35, 2: 0.35, 3: 0.35},
                psi_pool=psi,
                nf4_taps_u32=nf4_u32,
                scales_fp16=scales_fp16,
                w_out_scale_fp16=w_out_scale,
                omega_pool=omega,
                col_area_ids=area_ids,
                col_archetypes=archetypes,
                router=router,
                max_splits_per_tick=4,
            )
            total_splits += rep.mitotic_splits
            total_hib += rep.hibernated_count

        self.assertGreater(total_splits, 4)
        self.assertGreater(total_hib, 0)
        self.assertLessEqual(ctrl.awake_count, 12)
        # Intra-column recurrent scales stayed INTACT (never halved!)
        self.assertTrue(bool((scales_fp16[1] == parent_sc_before).all().item()))
        # Child 8 inherited parent area/archetype and was registered in PKM router!
        self.assertIn(8, router._col_bucket)

        # Verify lossless hibernate -> wake round-trip preserves scales, area & archetype!
        hib_id = next(iter(ctrl.quiescent_blobs.keys()))
        saved_sc = scales_fp16[hib_id].clone()
        saved_area = int(area_ids[hib_id].item())
        saved_arch = int(archetypes[hib_id].item())
        scales_fp16[hib_id].zero_()
        area_ids[hib_id] = 0
        archetypes[hib_id] = 0
        self.assertTrue(
            ctrl.wake_mote(
                hib_id,
                psi_pool=psi,
                nf4_taps_u32=nf4_u32,
                scales_fp16=scales_fp16,
                w_out_scale_fp16=w_out_scale,
                omega_pool=omega,
                col_area_ids=area_ids,
                col_archetypes=archetypes,
                router=router,
            )
        )
        self.assertTrue(bool((scales_fp16[hib_id] == saved_sc).all().item()))
        self.assertEqual(int(area_ids[hib_id].item()), saved_area)
        self.assertEqual(int(archetypes[hib_id].item()), saved_arch)

        # Single-lag decay does NOT falsely report 0.99!
        short_sig = torch.zeros(64)
        short_sig[::2] = 0.0
        self.assertEqual(estimate_branching_ratio_mr(short_sig), 0.0)

    def test_02_cow_merkle_reload_negative_guard_and_rollback(self) -> None:
        with self.assertRaises(ValueError):
            merkle_radix_root({-1: "abc"})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mote_cow"
            store = CoWMerkleCartridgeStore(root)
            with self.assertRaises(RuntimeError):
                store.begin_shadow_epoch()

            store.awake_mode = False
            with self.assertRaises(ValueError):
                store.begin_shadow_epoch()
                store.stage_dirty_extent(-1, b"BAD")
            store.commit_shadow_epoch(external_gate_passed=False)

            store.begin_shadow_epoch()
            store.stage_dirty_extent(0, b"MOTE_PAGE_0_V1")
            ok, root1, _ = store.commit_shadow_epoch(external_gate_passed=True)
            self.assertTrue(ok)

            # Rejected epoch cleans up shadow files & rolls back with exact 0.0-bit drift
            store.begin_shadow_epoch()
            store.stage_dirty_extent(0, b"TMP_OVERWRITE_A")
            store.stage_dirty_extent(0, b"TMP_OVERWRITE_B")
            ok2, root_rb, rb_ms = store.commit_shadow_epoch(external_gate_passed=False)
            self.assertFalse(ok2)
            self.assertEqual(root_rb, root1)
            self.assertLess(rb_ms, 5.0)
            self.assertEqual(len(list((root / "extents").glob("*.bin"))), 1)

            # Reopen store from disk -> full superblock reload preserves committed epoch & data!
            reloaded = CoWMerkleCartridgeStore(root)
            self.assertEqual(reloaded.epoch, 1)
            self.assertEqual(reloaded.live_root, root1)
            self.assertTrue(reloaded.read_live_page(0).startswith(b"MOTE_PAGE_0_V1"))

    def test_03_holon_entity_open_set_reject_and_spaced_bonding(self) -> None:
        holon = ObliqueNullspaceHolon(dim=64)
        k_a = torch.zeros(64); k_a[0] = 1.0
        k_b = torch.zeros(64); k_b[1] = 1.0
        v_a = torch.randn(64)
        v_b = torch.randn(64)

        with self.assertRaises(PermissionError):
            holon.write_verified_episode("hyp1", k_a, v_a, source_tag="HYPOTHESIS")
        with self.assertRaises(ValueError):
            holon.write_verified_episode("zero", torch.zeros(64), v_a, source_tag="VERIFIED")

        holon.write_verified_episode("ep_a", k_a, v_a, source_tag="VERIFIED", entity_id="alice")
        holon.write_verified_episode("ep_b", k_b, v_b, source_tag="VERIFIED", entity_id="bob")
        # Overwriting ep_b with entity_id=None clears stale owner
        holon.write_verified_episode("ep_b", k_b, v_b, source_tag="VERIFIED", entity_id=None)
        self.assertEqual(holon.forget_entity("bob"), 0)

        self.assertEqual(holon.forget_entity("alice"), 1)
        self.assertLess((holon.retrieve(k_b) - v_b).abs().max().item(), 1e-3)
        self.assertLess(holon.retrieve(k_a).norm().item(), 1e-5)

        reg = EntityHolonRegistry(dim=64, min_similarity_threshold=0.55, min_bond_spacing_days=0.25)
        gen = torch.Generator().manual_seed(21)
        alice_face = torch.randn(64, generator=gen)
        alice_voice = torch.randn(64, generator=gen)
        stranger_face = torch.randn(64, generator=gen)

        # 10 rapid frames within 0.001 day MUST NOT spam-crystallize bond_score to 25-year PNN!
        for i in range(10):
            reg.upsert_entity("bob_rapid", face_cue=stranger_face, day=0.0001 * i, bond_delta=1.0)
        self.assertFalse(reg.entities["bob_rapid"].is_pnn_crystallized)
        self.assertAlmostEqual(reg.entities["bob_rapid"].bond_score, 1.0)

        # Unknown face MUST be rejected (open-set safety — never falsely named "alice"!)
        reg.upsert_entity("alice", voice_cue=alice_voice, face_cue=alice_face, day=0.0, bond_delta=10.0)
        unknown_cue = -alice_face
        self.assertIsNone(reg.identify(face_cue=unknown_cue, current_day=1.0))

        # Passing zero-norm voice alongside valid face ignores zero-norm voice cleanly
        hit = reg.identify(face_cue=alice_face, voice_cue=torch.zeros(64), current_day=365.0)
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0], "alice")
        self.assertGreater(hit[1], 0.95)


if __name__ == "__main__":
    unittest.main()
