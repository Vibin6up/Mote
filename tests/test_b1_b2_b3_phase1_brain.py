# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Gate B-01..B-03 verification suite for Mote v0.6.0 (Sprints B1–B3)."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

import torch

from mote import (
    AREA_INDEX_BY_NAME,
    CANONICAL_64_AREAS,
    COLD_EXTENT_HEADER_BYTES,
    MOTE_ACTIVE_BYTES,
    MOTE_QUIESCENT_BYTES,
    MOTES_PER_COLD_EXTENT,
    MOTOR_SEED_AREA_IDS,
    WHITE_MATTER_TOTAL_BYTES,
    BrainCheckpointManager,
    CorticalPredictiveDictionarySuite,
    InterArealTractPlasticity,
    MultiTierSlabPager,
    PostMitosisPKMSpecializer,
    Tier0L2ControlPlaneSpec,
    ToriMind,
    WhiteMatterConnectome64,
    detect_host_simd_isa,
    pack_mote_batch_to_2560b,
    unpack_mote_batch_from_2560b,
)
from mote.column_engine import SparseMoteColumnPool, Tier0ControlPlane
from mote.holon_store import EXTENT_ALIGN_BYTES, CoWMerkleCartridgeStore
from mote.pkm_router import ProductKeyThalamicRouter


class TestB1B2B3Phase1Brain(unittest.TestCase):
    def test_01_b1_64_area_parcellation_and_exact_34816b_white_matter_packing(self) -> None:
        self.assertEqual(len(CANONICAL_64_AREAS), 64)
        self.assertEqual([a.area_idx for a in CANONICAL_64_AREAS], list(range(64)))
        self.assertEqual(len(AREA_INDEX_BY_NAME), 64)
        self.assertEqual(MOTOR_SEED_AREA_IDS, (28, 29, 63))

        # Byte locks unchanged
        cp_spec = Tier0L2ControlPlaneSpec()
        self.assertEqual(MOTE_ACTIVE_BYTES, 8_192)
        self.assertEqual(MOTE_QUIESCENT_BYTES, 2_560)
        self.assertEqual(cp_spec.inter_areal_white_matter_bytes, WHITE_MATTER_TOTAL_BYTES)
        self.assertEqual(WHITE_MATTER_TOTAL_BYTES, 34_816)
        self.assertEqual(cp_spec.total_bytes, 837_632)

        cp = Tier0ControlPlane(device="cpu", pin_l2=False)
        conn = WhiteMatterConnectome64(cp.white_matter_raw)
        self.assertEqual(conn.nbytes, 34_816)
        # Verify zero extra L2 bytes: slices alias control_plane.white_matter_raw directly
        self.assertEqual(conn.raw_u8.data_ptr(), cp.white_matter_raw.data_ptr())
        self.assertEqual(conn.w_tract_fp16.nbytes, 8_192)
        self.assertEqual(conn.sln_fp16.nbytes, 8_192)
        self.assertEqual(conn.myelin_gain_fp16.nbytes, 8_192)
        self.assertEqual(conn.delay_ticks_u8.nbytes, 4_096)
        self.assertEqual(conn.hierarchy_u8.nbytes, 64)
        self.assertEqual(conn.matrix_l1_gain_fp16.nbytes, 128)
        self.assertEqual(conn.z_astro_fp16.nbytes, 128)
        self.assertEqual(conn.pnn_maturity_fp16.nbytes, 128)
        self.assertEqual(conn.hemisphere_bias_fp16.nbytes, 128)
        self.assertEqual(conn.reserved_meta.nbytes, 5_568)

        # Every single one of the 64 areas must participate in at least one incoming or outgoing tract
        mask = conn.structural_mask_bool
        degree = mask.sum(dim=0) + mask.sum(dim=1)
        self.assertTrue(bool((degree > 0).all().item()))
        # Row fan-in normalized <= 0.65
        self.assertLessEqual(float(conn.w_tract_fp16.float().sum(dim=1).max().item()), 0.652)

        # SLN monotonicity: feedforward V1_foveal(0) -> TE(6) has SLN > 0.9, feedback < 0.1
        self.assertGreater(float(conn.sln_fp16[6, 0].item()), 0.90)
        self.assertLess(float(conn.sln_fp16[0, 6].item()), 0.10)

        # ToriMind wiring check
        tori = ToriMind(pool_capacity_motes=256, device="cpu")
        self.addCleanup(tori.close)
        n_assigned = tori.assign_canonical_64_areas()
        self.assertEqual(n_assigned, 256)
        self.assertEqual(int(torch.unique(tori.pool.col_area_ids[:256]).numel()), 64)
        self.assertEqual(tori.connectome.raw_u8.data_ptr(), tori.control_plane.white_matter_raw.data_ptr())

    def test_02_b1_sln_delay_ring_causal_wave_propagation_and_1000_tick_stability(self) -> None:
        conn = WhiteMatterConnectome64(device="cpu")
        # Inject single impulse at V1_foveal (0) on tick 0; trace causal wave to V2(2)->V4(4)->TEO(5)->TE(6)->BA44(23)/DMN(39)
        ff_cur = torch.zeros((64, 4), dtype=torch.float32)
        fb_cur = torch.zeros((64, 4), dtype=torch.float32)
        pulse = torch.tensor([1.0, 0.5, -0.25, 0.75], dtype=torch.float32)

        seen_tick: dict[int, int] = {}
        for t in range(16):
            inp_ff = ff_cur.clone()
            if t == 0:
                inp_ff[0] = pulse
            out_ff, out_fb = conn.step_delay_ring(inp_ff, fb_cur)
            ff_cur = out_ff
            fb_cur = out_fb
            for aid in (2, 4, 5, 6, 23, 39):
                if aid not in seen_tick and float(out_ff[aid].norm().item()) > 1e-6:
                    seen_tick[aid] = t

        # Strict causal hierarchy arrival order
        for aid in (2, 4, 5, 6, 23, 39):
            self.assertIn(aid, seen_tick, f"Area {aid} never received causal wave from V1_foveal.")
        self.assertLess(seen_tick[2], seen_tick[4])
        self.assertLess(seen_tick[4], seen_tick[5])
        self.assertLess(seen_tick[5], seen_tick[6])
        self.assertLess(seen_tick[6], seen_tick[23])
        self.assertLess(seen_tick[6], seen_tick[39])

        # Verify bounded energy over 1,000 continuous driven ticks (zero NaN/Inf/explosion)
        gen = torch.Generator().manual_seed(7)
        max_energy = 0.0
        for _ in range(1_000):
            drive = 0.8 * torch.randn((64, 4), generator=gen)
            out_ff, out_fb = conn.step_delay_ring(ff_cur + drive, fb_cur + 0.5 * drive, shunt_kappa=0.5)
            self.assertTrue(bool(torch.isfinite(out_ff).all().item()))
            self.assertTrue(bool(torch.isfinite(out_fb).all().item()))
            e = float(max(out_ff.norm(dim=-1).max().item(), out_fb.norm(dim=-1).max().item()))
            max_energy = max(max_energy, e)
            ff_cur, fb_cur = out_ff, out_fb
        self.assertLess(max_energy, 1.5)  # Rational shunt psi/(1 + 0.5||psi||^2) caps peak norm <= 0.707

        # Hierarchical Hensch PNN cascade: hier 0 matures faster than hier 6 initially
        conn.pnn_maturity_fp16.zero_()
        act = torch.ones((64,), dtype=torch.float32)
        for _ in range(20):
            conn.step_pnn_critical_periods(act, dt=0.5, base_rate=0.08)
        h0_mean = float(conn.pnn_maturity_fp16[conn.hierarchy_u8 == 0].float().mean().item())
        h6_mean = float(conn.pnn_maturity_fp16[conn.hierarchy_u8 == 6].float().mean().item())
        self.assertGreater(h0_mean, h6_mean)

    def test_03_b2_slab_pager_1m_virtual_neurons_dwell_and_zero_awake_nvme_writes(self) -> None:
        self.assertIn(detect_host_simd_isa(), ("AVX-512", "AVX2", "SCALAR"))
        self.assertEqual(COLD_EXTENT_HEADER_BYTES + MOTES_PER_COLD_EXTENT * MOTE_QUIESCENT_BYTES, EXTENT_ALIGN_BYTES)

        # Round-trip pack/unpack losslessness check (within int8 quantization step <= 1/127)
        gen = torch.Generator().manual_seed(123)
        psi_src = torch.randn((8, 256, 4), generator=gen).clamp(-0.95, 0.95)
        scales_src = torch.rand((8, 8), generator=gen).clamp_min(0.01).to(torch.float16)
        wo_src = torch.rand((8,), generator=gen).clamp_min(0.05).to(torch.float16)
        om_src = torch.rand((8,), generator=gen).clamp_min(0.5)
        area_src = torch.arange(8, dtype=torch.int32)
        arch_src = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.uint8)
        gen_src = torch.arange(10, 18, dtype=torch.int32)
        taps_src = torch.randint(0, 0x00FFFFFF, (8, 256), generator=gen, dtype=torch.int32)

        packed = pack_mote_batch_to_2560b(
            psi_bx256x4=psi_src,
            scales_bx8_fp16=scales_src,
            w_out_scale_b_fp16=wo_src,
            omega_mean_b=om_src,
            area_id_b=area_src,
            archetype_b=arch_src,
            generation_b=gen_src,
            nf4_taps_bx256_i32=taps_src,
        )
        self.assertEqual(tuple(packed.shape), (8, 2_560))
        unpacked = unpack_mote_batch_from_2560b(packed)
        self.assertLess(float((unpacked["psi"] - psi_src).abs().max().item()), 1.0 / 126.0)
        self.assertTrue(bool(torch.equal(unpacked["scales_fp16"], scales_src)))
        self.assertTrue(bool(torch.equal(unpacked["w_out_scale_fp16"], wo_src)))
        self.assertTrue(bool(torch.equal(unpacked["area_id"], area_src)))
        self.assertTrue(bool(torch.equal(unpacked["archetype"], arch_src)))
        self.assertTrue(bool(torch.equal(unpacked["generation"], gen_src)))
        self.assertTrue(bool(torch.equal(unpacked["nf4_taps_u32"], taps_src)))

        # >= 1,048,576 virtual neurons (4,096 Motes) paged cleanly across a tiny 64-Mote hot VRAM pool
        with tempfile.TemporaryDirectory(prefix="mote_pager_") as tmp:
            store = CoWMerkleCartridgeStore(tmp)
            pool = SparseMoteColumnPool(n_motes=64, device="cpu")
            pager = MultiTierSlabPager(
                pool,
                max_virtual_motes=4_096,
                warm_ram_capacity_motes=4_096,
                cold_store=store,
                min_dwell_ticks=10,
                max_nvme_quota_bytes=8 * 1024 * 1024,
            )
            start, end = pager.allocate_virtual_motes(4_096)
            self.assertEqual(end - start, 4_096)
            self.assertEqual((end - start) * 256, 1_048_576)

            # Page first 64 virtual Motes into VRAM at tick 0
            slots0, def0 = pager.prefetch_to_vram(list(range(64)), current_tick=0)
            self.assertEqual(len(slots0), 64)
            self.assertEqual(len(def0), 0)

            # Attempt eviction at tick 5 (< tau_dwell=10): MUST be blocked!
            self.assertFalse(pager.evict_vram_slot_to_warm(0, current_tick=5))
            _, def_early = pager.prefetch_to_vram([4_000], current_tick=5)
            self.assertEqual(def_early, [4_000])
            self.assertGreater(pager.dwell_blocks_total, 0)

            # Awake cold flush MUST raise & keep awake NVMe writes blocked
            with self.assertRaises(RuntimeError):
                pager.flush_warm_range_to_cold_sleep([100, 101])
            self.assertEqual(store.awake_write_count, 0)

            # Page high Motes at tick 12 (>= tau_dwell=10): succeeds seamlessly!
            slots_hi, def_hi = pager.prefetch_to_vram(list(range(4_000, 4_032)), current_tick=12)
            self.assertEqual(len(slots_hi), 32)
            self.assertEqual(len(def_hi), 0)

            # Sleep-epoch cold flush of 1,000 Motes -> 2 x 2 MiB extents (4 MiB <= 8 MiB quota)
            pager.awake_mode = False
            warm_ids = (pager.warm_owner >= 0).nonzero(as_tuple=False).reshape(-1)[:1_000].tolist()
            cold_gids = [int(pager.warm_owner[ws].item()) for ws in warm_ids]
            pages = pager.flush_warm_range_to_cold_sleep(warm_ids)
            self.assertEqual(len(pages), 2)
            self.assertEqual(pager.cold_bytes_written, 2 * EXTENT_ALIGN_BYTES)

            # Page a cold-flushed Mote back into VRAM seamlessly at tick 30
            pager.awake_mode = True
            target_gid = cold_gids[0]
            self.assertEqual(int(pager.page_table_warm[target_gid].item()), -1)
            self.assertGreaterEqual(int(pager.page_table_cold[target_gid].item()), 0)
            s_cold, d_cold = pager.prefetch_to_vram([target_gid], current_tick=30)
            self.assertEqual(len(s_cold), 1)
            self.assertEqual(len(d_cold), 0)

            # Quota guard blocks over-budget sleep flush
            pager.awake_mode = False
            extra_warm = (pager.warm_owner >= 0).nonzero(as_tuple=False).reshape(-1)[:2_000].tolist()
            with self.assertRaises(OSError):
                pager.flush_warm_range_to_cold_sleep(extra_warm)

    def test_04_b2_atomic_0600_brain_checkpoint_restart_reload_and_tamper_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mote_ckpt_") as tmp:
            ckpt = BrainCheckpointManager(tmp)
            tori_a = ToriMind(pool_capacity_motes=256, device="cpu")
            self.addCleanup(tori_a.close)
            tori_a.assign_canonical_64_areas()
            tori_a.step_awake_tick(want_to_speak=False)
            tori_a.observe_person(
                "caregiver_1",
                voice_cue=torch.randn((128,), generator=torch.Generator().manual_seed(1)),
                face_cue=torch.randn((128,), generator=torch.Generator().manual_seed(2)),
                bond_delta=5.5,
            )
            tori_a.holon.write_verified_episode(
                "ep_alpha",
                torch.randn((128,), generator=torch.Generator().manual_seed(3)),
                torch.randn((128,), generator=torch.Generator().manual_seed(4)),
            )

            # Awake write blocked
            with self.assertRaises(RuntimeError):
                ckpt.save_checkpoint(tori_a, allow_sleep_transition=False)

            sb1 = ckpt.save_checkpoint(tori_a, wall_unix_s=1_000.0, allow_sleep_transition=True)
            # Check strict 0600 permissions on superblock and shards
            sb1_path = Path(tmp) / f"brain_ckpt_{sb1['epoch'] & 1}.json"
            self.assertEqual(stat.S_IMODE(os.stat(sb1_path).st_mode), 0o600)
            for fname in sb1["shard_files"].values():
                self.assertEqual(stat.S_IMODE(os.stat(Path(tmp) / "shards" / fname).st_mode), 0o600)

            # Save a second epoch then corrupt its shard to force fallback to epoch 1
            tori_a.step_awake_tick(want_to_speak=False)
            sb2 = ckpt.save_checkpoint(tori_a, wall_unix_s=1_100.0, allow_sleep_transition=True)
            corrupt_shard = Path(tmp) / "shards" / sb2["shard_files"]["0"]
            raw = bytearray(corrupt_shard.read_bytes())
            raw[len(raw) // 2] ^= 0xFF
            corrupt_shard.write_bytes(bytes(raw))

            tori_b = ToriMind(pool_capacity_motes=256, device="cpu")
            self.addCleanup(tori_b.close)
            info = ckpt.load_latest_checkpoint(tori_b, resume_wall_unix_s=4_600.0)
            self.assertTrue(info["fell_back"])
            self.assertEqual(info["epoch"], sb1["epoch"])
            self.assertEqual(tori_b.tick, 1)
            self.assertIn("caregiver_1", tori_b.entities.entities)
            self.assertIn("ep_alpha", tori_b.holon._keys)
            # Wall-clock gap of 3,600 s applied cleanly
            self.assertAlmostEqual(info["wall_gap_s"], 3_600.0, places=3)
            self.assertGreater(info["gap_ticks_advanced"], 100_000)

    def test_05_b3_inter_areal_tract_learning_omp1_myelination_and_pkm_sister_divergence(self) -> None:
        conn = WhiteMatterConnectome64(device="cpu")
        plast = InterArealTractPlasticity(conn)

        # Pick a canonical edge with delay >= 2 ticks: V1_foveal(0) -> TE(6) has delay 2? Check!
        src, dst = 6, 39  # TE(6) -> PCC_dmn(39) has delay = 3 ticks
        self.assertGreaterEqual(int(conn.delay_ticks_u8[dst, src].item()), 2)
        d_init = int(conn.delay_ticks_u8[dst, src].item())
        w_init = float(conn.w_tract_fp16[dst, src].item())
        m_init = float(conn.myelin_gain_fp16[dst, src].item())

        # Prime delay ring with coherent pattern on src and dst
        pat = torch.tensor([0.9, 0.8, 0.7, 0.6], dtype=torch.float32)
        ff_in = torch.zeros((64, 4), dtype=torch.float32)
        fb_in = torch.zeros((64, 4), dtype=torch.float32)
        ff_in[src] = pat
        for _ in range(4):
            conn.step_delay_ring(ff_in, fb_in)

        psi_curr = torch.zeros((64, 4), dtype=torch.float32)
        psi_curr[dst] = pat

        # 1. Pure commuting shift (stretch_p=1.0) MUST block plasticity completely
        r_comm = plast.step_tract_plasticity(psi_curr, ach=1.0, da=1.0, stretch_p=1.0, shift_b=0.5)
        self.assertFalse(r_comm["applied"])
        self.assertEqual(float(conn.w_tract_fp16[dst, src].item()), w_init)

        # 2. PNN == 1.0 MUST freeze plasticity on dst
        conn.pnn_maturity_fp16[dst] = 1.0
        r_pnn = plast.step_tract_plasticity(psi_curr, ach=1.0, da=1.0, stretch_p=1.5, shift_b=0.5)
        self.assertTrue(r_pnn["applied"])
        self.assertEqual(float(conn.w_tract_fp16[dst, src].item()), w_init)

        # 3. Plastic regime (PNN == 0.0, non-commuting novelty): strengthens W, boosts myelin, trims delay!
        conn.pnn_maturity_fp16[dst] = 0.0
        total_trimmed = 0
        for _ in range(15):
            ff_in[src] = pat
            conn.step_delay_ring(ff_in, fb_in)
            r = plast.step_tract_plasticity(psi_curr, ach=1.0, da=1.0, stretch_p=1.5, shift_b=0.5)
            total_trimmed += int(r["delays_trimmed"])

        self.assertGreater(float(conn.w_tract_fp16[dst, src].item()), w_init)
        self.assertGreater(float(conn.myelin_gain_fp16[dst, src].item()), m_init)
        self.assertLess(int(conn.delay_ticks_u8[dst, src].item()), d_init)
        self.assertGreater(total_trimmed, 0)

        # Post-mitosis PKM sister-Mote key divergence
        router = ProductKeyThalamicRouter(device="cpu")
        spec = PostMitosisPKMSpecializer()
        gen = torch.Generator().manual_seed(42)
        k_parent = torch.randn((126,), generator=gen)
        spec.register_seed_key(10, k_parent)
        kp0, kc0 = spec.on_mitotic_bud(10, 11, router, init_ortho_eps=0.05)
        cos_start = float((kp0 * kc0).sum().item())
        self.assertGreater(cos_start, 0.99)

        q = torch.randn((126,), generator=gen)
        for _ in range(10):
            spec.specialize_sister_pair(10, 11, q, da=1.0, lp=0.8, router=router, lr=0.25)
        cos_end = float((spec.keys_126[10] * spec.keys_126[11]).sum().item())
        self.assertLess(cos_end, cos_start - 0.3)

    def test_06_b3_backprop_free_v1_a1_diva_predictive_coding_dictionaries(self) -> None:
        suite = CorticalPredictiveDictionarySuite(seed=99)
        gen = torch.Generator().manual_seed(77)

        # Construct low-rank structured sensory streams so sparse dictionaries genuinely compress & learn
        basis_v = torch.randn((6, 48), generator=gen)
        basis_a = torch.randn((6, 48), generator=gen)
        basis_d = torch.randn((5, 36), generator=gen)
        vis_batch = torch.randn((16, 6), generator=gen) @ basis_v
        aud_batch = torch.randn((16, 6), generator=gen) @ basis_a
        diva_batch = torch.randn((16, 5), generator=gen) @ basis_d

        # Ensure shift-stretch gate rejects flat commuting noise
        r_block = suite.a1_cochlear_dict.learn_local(aud_batch, stretch_p=1.0, shift_b=0.5)
        self.assertFalse(r_block["applied"])

        # Verify monotonic error drop across V1 -> TE, A1 & DIVA sidetone dictionaries (zero backprop)
        v1_errs, te_errs, a1_errs, diva_errs = [], [], [], []
        for _ in range(25):
            rv = suite.step_visual(vis_batch, lr=0.10, ach=1.0, pnn_maturity=0.0)
            ra = suite.step_auditory(aud_batch, lr=0.10, ach=1.0, pnn_maturity=0.0)
            rd = suite.step_vocal_sidetone(diva_batch, lr=0.10, ach=1.0, pnn_maturity=0.0)
            v1_errs.append(float(rv["v1"]["err_after"]))
            te_errs.append(float(rv["te"]["err_after"]))
            a1_errs.append(float(ra["err_after"]))
            diva_errs.append(float(rd["err_after"]))

        self.assertLess(v1_errs[-1], v1_errs[0] * 0.5)
        self.assertLess(a1_errs[-1], a1_errs[0] * 0.5)
        self.assertLess(diva_errs[-1], diva_errs[0] * 0.5)
        self.assertLess(te_errs[-1], te_errs[0] * 0.85)

        # Verify Oja unit-column normalization holds (no unbounded drift)
        for d in (
            suite.v1_contour_dict,
            suite.te_object_dict,
            suite.a1_cochlear_dict,
            suite.diva_sidetone_dict,
        ):
            norms = d.atoms.norm(dim=0)
            self.assertLess(float((norms - 1.0).abs().max().item()), 1e-4)


if __name__ == "__main__":
    unittest.main()
