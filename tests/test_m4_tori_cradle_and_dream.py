# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Gate M-05 verification suite for Tori Phase-1 Full-Cortex Cradle & Shadow Dream Consolidator."""

from __future__ import annotations

import unittest

import torch

from mote import (
    BRAIN_SUBSYSTEM_ARCHITECTURE,
    BlindEvalProbe,
    BlindExternalEvaluator,
    DIVAVocalController,
    DifferentiableVocalTract12DOF,
    DreamReplayEpisode,
    GODIVACompetitiveQueue,
    LismanIdiartThetaGammaWM,
    OmegaLexicalGrounder,
    PagingSafeBTSPRing,
    RRNSAutobiographicalClock,
    ShadowDreamVerifierNode,
    SourceTag,
    ToriMind,
    VirtualMotorEfferenceBus,
    VirtualSidetoneAndCochlearEars,
    assert_disjoint_splits,
)
from mote.column_engine import SparseMoteColumnPool, Tier0ControlPlane
from mote.growth import GyrencephalicGrowthController
from mote.holon_store import ObliqueNullspaceHolon
from mote.motivation import compute_empowerment_bits
from mote.nf4 import AwakePlasticityOverlay
from mote.pkm_router import ProductKeyThalamicRouter


class TestM4ToriCradleAndDream(unittest.TestCase):
    def test_01_vocal_tract_12dof_fluid_synthesis_empowerment_and_backend_upgrade(self) -> None:
        vt = DifferentiableVocalTract12DOF()
        ears = VirtualSidetoneAndCochlearEars()
        diva = DIVAVocalController()

        # Distinct vowels (/a/ open-low-back vs /i/ close-high-front)
        u_a = torch.tensor([0.0, 0.7, 0.8, -0.5, 0.9, -0.6, -0.7, -0.5, 0.8, -0.4, -0.8, 0.2])
        u_i = torch.tensor([0.2, 0.7, 0.8, -0.5, -0.7, 0.9, 0.8, 0.1, -0.2, -0.7, -0.8, 0.3])

        # Silent inner thought produces exact zero audio
        silent_pcm = vt.synthesize_frame(u_a, g_spk=False)
        self.assertEqual(float(silent_pcm.abs().max().item()), 0.0)

        # Continuous-phase 24 kHz synthesis across frames
        f1 = vt.synthesize_frame(u_a, g_spk=True)
        f2 = vt.synthesize_frame(u_a, g_spk=True)
        self.assertEqual(tuple(f1.shape), (600,))
        self.assertTrue(bool(torch.isfinite(f1).all().item()))
        self.assertGreater(float(f1.norm().item()), 1.0)
        # Boundary continuity between consecutive frames of the same vowel
        step_internal = float((f1[1:] - f1[:-1]).abs().max().item())
        step_boundary = float(abs(float(f2[0].item()) - float(f1[-1].item())))
        self.assertLess(step_boundary, step_internal * 1.5 + 0.05)

        env_a = ears.cochlear_envelope(f1)
        env_i = ears.cochlear_envelope(vt.synthesize_frame(u_i, g_spk=True))
        cos_ai = float((env_a * env_i).sum().item()) / max(1e-8, float(env_a.norm() * env_i.norm()))
        self.assertLess(cos_ai, 0.92)

        # Empowerment Jacobian: > 1.0 bit when active, exact 0.0 when silent or faulted
        j_on = diva.acoustic_jacobian(u_a, g_spk=True, speaker_operational=True)
        j_off = diva.acoustic_jacobian(u_a, g_spk=False, speaker_operational=True)
        j_fault = diva.acoustic_jacobian(u_a, g_spk=True, speaker_operational=False)
        self.assertGreater(compute_empowerment_bits(j_on), 1.0)
        self.assertEqual(compute_empowerment_bits(j_off), 0.0)
        self.assertEqual(compute_empowerment_bits(j_fault), 0.0)

        # Upgradeable backend swap (12-DOF command bus unchanged) + DIVA sidetone adaptation
        prev_backend = vt.upgrade_backend("aero_acoustic_2d_v2")
        self.assertEqual(prev_backend, "waveguide_1d_v1")
        f_v2 = vt.synthesize_frame(u_a, g_spk=True)
        env_v2 = ears.cochlear_envelope(f_v2)
        self.assertGreater(float((env_v2 - env_a).norm().item()), 0.01)

        err_first = diva.adapt_from_sidetone(u_a, env_v2, target_cochlear_24=env_v2)
        err_last = err_first
        for _ in range(15):
            err_last = diva.adapt_from_sidetone(u_a, env_v2, target_cochlear_24=env_v2)
        self.assertLess(err_last, err_first * 0.25)

        vt.upgrade_backend("human_fidelity_3d_v3")
        f_v3 = vt.synthesize_frame(u_a, g_spk=True)
        self.assertTrue(bool(torch.isfinite(f_v3).all().item()))
        with self.assertRaises(ValueError):
            vt.upgrade_backend("invalid_backend_v9")

    def test_02_agency_separation_22ms_sidetone_barge_in_fault_and_lombard(self) -> None:
        vt_self = DifferentiableVocalTract12DOF(seed=10)
        vt_human = DifferentiableVocalTract12DOF(seed=99)
        u_self = torch.tensor([-0.3, 0.7, 0.8, -0.5, 0.6, -0.4, -0.3, -0.4, 0.5, -0.2, -0.5, 0.1])
        u_human = torch.tensor([0.55, 0.9, 0.95, -0.6, -0.6, 0.8, 0.7, 0.2, -0.2, -0.6, -0.6, 0.4])

        # 1. SELF_INNER (silent thought: zero speaker PCM, zero ear PCM)
        ears_inner = VirtualSidetoneAndCochlearEars()
        out_inner = ears_inner.process_tick(
            speaker_pcm=None,
            g_spk=False,
            internal_thought_vec=torch.ones(16),
            tick=1,
        )
        self.assertEqual(out_inner.source_tag, SourceTag.SELF_INNER)
        self.assertEqual(float(out_inner.delayed_sidetone_pcm.abs().max().item()), 0.0)
        self.assertEqual(float(out_inner.ear_pcm.abs().max().item()), 0.0)

        # 2. SELF_VOCAL (exact 22 ms = 528 samples delay + partial 0.35x Eliades & Wang attenuation)
        ears_self = VirtualSidetoneAndCochlearEars()
        pcm0 = vt_self.synthesize_frame(u_self, g_spk=True)
        out0 = ears_self.process_tick(speaker_pcm=pcm0, g_spk=True, tick=1)
        self.assertEqual(ears_self.delay_samples, 528)
        self.assertEqual(float(out0.delayed_sidetone_pcm[:528].abs().max().item()), 0.0)
        self.assertGreater(float(out0.delayed_sidetone_pcm[528:].abs().max().item()), 0.0)

        out1 = ears_self.process_tick(
            speaker_pcm=vt_self.synthesize_frame(u_self, g_spk=True), g_spk=True, tick=2
        )
        out2 = ears_self.process_tick(
            speaker_pcm=vt_self.synthesize_frame(u_self, g_spk=True), g_spk=True, tick=3
        )
        self.assertEqual(out2.source_tag, SourceTag.SELF_VOCAL)
        self.assertFalse(out2.barge_in_stn_brake)
        ratio = float(out2.attenuated_cochlear_24.norm().item()) / max(
            1e-6, float(out2.cochlear_env_24.norm().item())
        )
        self.assertGreater(ratio, 0.15)  # Partial attenuation, NEVER erased
        self.assertLess(ratio, 0.70)     # Clearly attenuated vs unpredicted speech

        # 3. VOCAL_ACTUATOR_FAULT (muted/broken speaker emits EpistemicQuestion)
        ears_fault = VirtualSidetoneAndCochlearEars()
        ears_fault.process_tick(
            speaker_pcm=vt_self.synthesize_frame(u_self, g_spk=True),
            g_spk=True,
            speaker_hw_operational=False,
            tick=1,
        )
        out_f = ears_fault.process_tick(
            speaker_pcm=vt_self.synthesize_frame(u_self, g_spk=True),
            g_spk=True,
            speaker_hw_operational=False,
            tick=2,
        )
        self.assertEqual(out_f.source_tag, SourceTag.VOCAL_ACTUATOR_FAULT)
        self.assertIsNotNone(out_f.question)
        assert out_f.question is not None
        self.assertEqual(out_f.question.why_syndrome, "vocal_actuator_fault")

        # 4. OTHER_AGENT barge-in triggers STN brake in 1 tick (25 ms <= 50 ms)
        human_pcm = vt_human.synthesize_frame(u_human, g_spk=True) * 1.4
        out_barge = ears_self.process_tick(
            speaker_pcm=vt_self.synthesize_frame(u_self, g_spk=True),
            g_spk=True,
            aec_mic_pcm=human_pcm,
            tick=4,
        )
        self.assertEqual(out_barge.source_tag, SourceTag.OTHER_AGENT)
        self.assertTrue(out_barge.barge_in_stn_brake)

        # 5. Broadband room noise triggers Lombard boost WITHOUT false barge-in
        ears_noise = VirtualSidetoneAndCochlearEars()
        ngen = torch.Generator(device="cpu").manual_seed(777)
        for t in range(1, 6):
            white = torch.randn((600,), generator=ngen) * 0.25
            out_n = ears_noise.process_tick(speaker_pcm=None, g_spk=False, aec_mic_pcm=white, tick=t)
            self.assertFalse(out_n.barge_in_stn_brake)
        self.assertGreater(out_n.spectral_flatness, 0.62)
        self.assertGreater(out_n.lombard_boost, 0.10)

    def test_03_theta_gamma_wm_godiva_queue_paging_safe_btsp_and_omega_grounding(self) -> None:
        cp = Tier0ControlPlane(device="cpu", pin_l2=False)
        try:
            wm = LismanIdiartThetaGammaWM(cp.theta_gamma_wm)
            godiva = GODIVACompetitiveQueue(wm)
            gen = torch.Generator(device="cpu").manual_seed(123)
            items = [torch.randn((128,), generator=gen) for _ in range(8)]
            labels = [f"tok_{i}" for i in range(8)]
            self.assertEqual(wm.load_sequence(items, labels=labels), 8)

            recalled = []
            while True:
                popped = godiva.pop_next_slot()
                if popped is None:
                    break
                recalled.append(popped[1])
            self.assertEqual(recalled, labels)

            # Non-commutative sequence chunking: A->B differs from B->A
            wm.load_sequence([items[0], items[1]])
            ab = wm.chunk_sequence_noncommutative(n_slots=2)
            wm.load_sequence([items[1], items[0]])
            ba = wm.chunk_sequence_noncommutative(n_slots=2)
            self.assertLess(float((ab * ba).sum().item()), 0.5)

            # Paging-safe 128-tick BTSP ring bridges 2.0 s (80 ticks) across a hibernated column
            pool = SparseMoteColumnPool(n_motes=32, device="cpu", control_plane=cp, max_awake=32)
            overlay = AwakePlasticityOverlay(max_awake=32, device="cpu")
            overlay.delta_w_bf16 = pool.bf16_overlay
            growth = GyrencephalicGrowthController(max_awake_motes=32)
            growth.register_neonatal_seed(32)
            router = ProductKeyThalamicRouter(codebooks_fp16=cp.pkm_codebooks, device="cpu")
            for c in range(32):
                pool.col_awake_slots[c] = c
                router.register_column(c, torch.randn((126,), generator=gen), vram_resident=True)

            ring = PagingSafeBTSPRing(cp.btsp_ring)
            ring.record_tick(tick=5, active_ids=torch.tensor([20], dtype=torch.int32))
            # Hibernate column 20 to 2,560 B quiescent blob
            growth.records[20].is_neonatal_core = False
            hib = growth.hibernate_lru_warm_motes(
                pool.psi_pool,
                pool.nf4_taps_u32,
                pool.scales_fp16,
                pool.w_out_scale_fp16,
                pool.omega_pool,
                pool.col_area_ids,
                pool.col_archetypes,
                count=1,
                col_awake_slots=pool.col_awake_slots,
                overlay=overlay,
                router=router,
            )
            self.assertEqual(hib, 1)
            self.assertFalse(growth.records[20].is_awake)

            credited = ring.apply_delayed_btsp(
                current_tick=85,  # 80 ticks = 2.0 s delay
                delay_ticks=80,
                mod_gain=1.0,
                pool=pool,
                overlay=overlay,
                growth=growth,
                router=router,
            )
            self.assertIn(20, credited)
            self.assertTrue(growth.records[20].is_awake)
            self.assertGreater(float(overlay.delta_w_bf16[int(pool.col_awake_slots[20].item())].float().norm().item()), 0.0)

            # Cross-situational Omega word-referent crystallization
            holon = ObliqueNullspaceHolon(dim=128)
            grounder = OmegaLexicalGrounder()
            apple_v = torch.randn((128,), generator=gen)
            cup_v = torch.randn((128,), generator=gen)
            ball_v = torch.randn((128,), generator=gen)

            tag1, ref1 = grounder.observe_utterance_scene("apple", {"apple": apple_v, "cup": cup_v}, holon=holon)
            self.assertEqual(tag1, SourceTag.HYPOTHESIS)
            self.assertIsNone(ref1)
            tag2, ref2 = grounder.observe_utterance_scene("apple", {"apple": apple_v, "ball": ball_v}, holon=holon)
            self.assertEqual(tag2, SourceTag.HYPOTHESIS)
            self.assertIsNone(ref2)
            tag3, ref3 = grounder.observe_utterance_scene("apple", {"apple": apple_v, "cup": cup_v}, holon=holon)
            self.assertEqual(tag3, SourceTag.VERIFIED)
            self.assertEqual(ref3, "apple")
            self.assertIn("lex:apple", holon._keys)
        finally:
            cp.close()

    def test_04_tori_mind_8_subsystems_dmn_world_echo_reboot_gap_and_entity_memory(self) -> None:
        tori = ToriMind(pool_capacity_motes=512)
        self.addCleanup(tori.close)

        status = tori.subsystem_status()
        self.assertEqual(len(status), 8)
        self.assertTrue(all(status[name] for name in BRAIN_SUBSYSTEM_ARCHITECTURE))
        self.assertTrue(tori.store.awake_mode)

        # Quiet-room DMN silent reflection -> HYPOTHESIS staged, V1 == 0.0, dtau_int advances
        r_dmn = tori.step_awake_tick(aec_mic_pcm=None, camera_rgb=None, want_to_speak=False)
        self.assertEqual(r_dmn.source_tag, SourceTag.QUIET_ROOM)
        self.assertGreater(tori.clock.tau_int, 0.0)
        self.assertEqual(float(tori.control_plane.areal_cavities[:, 0].abs().max().item()), 0.0)
        self.assertEqual(float(tori.control_plane.areal_cavities[:, 1].abs().max().item()), 0.0)
        self.assertIsNotNone(r_dmn.dmn_hypothesis_id)
        hid = str(r_dmn.dmn_hypothesis_id)
        self.assertNotIn(hid, tori.holon._keys)

        # World-echo gate: orthogonal echo rejected; matching echo promoted to VERIFIED
        pred_v = tori.hypothesis_buffer[hid].pred_vec.clone()
        ortho = pred_v.clone()
        ortho = torch.roll(ortho, shifts=1)
        ortho = ortho - (ortho @ pred_v) * pred_v
        ok_bad, g_bad = tori.verify_hypothesis_with_world_echo(hid, ortho)
        self.assertFalse(ok_bad)
        self.assertLess(g_bad, 0.65)
        self.assertNotIn(hid, tori.holon._keys)

        ok_good, g_good = tori.verify_hypothesis_with_world_echo(hid, pred_v)
        self.assertTrue(ok_good)
        self.assertGreaterEqual(g_good, 0.99)
        self.assertIn(hid, tori.holon._keys)

        # Live camera + speech + barge-in stops g_spk_actual within 1 tick (25 ms <= 50 ms)
        cam = torch.rand((64, 64, 3), generator=torch.Generator().manual_seed(55))
        u_self = torch.tensor([-0.2, 0.7, 0.8, -0.5, 0.5, -0.3, -0.2, -0.3, 0.4, -0.2, -0.4, 0.1])
        r_spk1 = tori.step_awake_tick(camera_rgb=cam, want_to_speak=True, vocal_cmd_12=u_self)
        self.assertTrue(r_spk1.g_spk_actual)
        vt_h = DifferentiableVocalTract12DOF(seed=99)
        u_h = torch.tensor([0.55, 0.9, 0.95, -0.6, -0.6, 0.8, 0.7, 0.2, -0.2, -0.6, -0.6, 0.4])
        r_barge = tori.step_awake_tick(
            camera_rgb=cam,
            aec_mic_pcm=vt_h.synthesize_frame(u_h, g_spk=True) * 1.5,
            want_to_speak=True,
            vocal_cmd_12=u_self,
        )
        self.assertTrue(r_barge.barge_in_fired)
        r_after = tori.step_awake_tick(camera_rgb=cam, want_to_speak=True, vocal_cmd_12=u_self)
        self.assertFalse(r_after.g_spk_actual)

        # Zero awake NVMe writes enforced across all awake ticks
        self.assertEqual(tori.store.awake_write_count, 0)

        # Telescoping RRNS clock unbinding returns to identity [1, 0, 0, 0]
        clk = RRNSAutobiographicalClock()
        qgen = torch.Generator().manual_seed(11)
        for _ in range(5):
            clk.close_episode_shell(torch.randn((4,), generator=qgen))
        origin = clk.unbind_to_origin()
        err_q = min(
            float((origin - torch.tensor([1.0, 0.0, 0.0, 0.0])).norm().item()),
            float((origin + torch.tensor([1.0, 0.0, 0.0, 0.0])).norm().item()),
        )
        self.assertLess(err_q, 1e-4)

        # Wall-clock reboot gap shifts phase & decays eligibility
        day_before = tori.clock.current_day
        ticks_adv, decay = tori.handle_wall_clock_reboot_gap(3600.0)
        self.assertGreater(ticks_adv, 100_000)
        self.assertGreater(tori.clock.current_day, day_before)
        self.assertLess(decay, 1e-6)

        # Multi-session EntityID recognition + 1-click forget_person
        egen = torch.Generator().manual_seed(321)
        v_alice = torch.randn((128,), generator=egen)
        f_alice = torch.randn((128,), generator=egen)
        eid, _, known = tori.observe_person("alice", voice_cue=v_alice, face_cue=f_alice, bond_delta=6.0)
        self.assertEqual(eid, "alice")
        self.assertFalse(known)
        tori.holon.write_verified_episode("ep:alice_hi", v_alice, f_alice, source_tag="VERIFIED", entity_id="alice")
        eid2, score2, known2 = tori.observe_person(None, voice_cue=v_alice, face_cue=f_alice)
        self.assertEqual(eid2, "alice")
        self.assertTrue(known2)
        self.assertGreater(score2, 0.9)
        removed_reg, removed_eps = tori.forget_person("alice")
        self.assertTrue(removed_reg)
        self.assertEqual(removed_eps, 1)

        # +v / -v active probe unconfounds temporal drift from spatial gradient
        drift, grad = VirtualMotorEfferenceBus.unconfound_drift_vs_gradient(obs_plus_v=0.9, obs_minus_v=0.1)
        self.assertAlmostEqual(drift, 0.5, places=6)
        self.assertAlmostEqual(grad, 0.4, places=6)

    def test_05_shadow_dream_consolidator_disjoint_blind_eval_and_sub_ms_zero_bit_rollback(self) -> None:
        tori = ToriMind(pool_capacity_motes=512)
        self.addCleanup(tori.close)

        gen = torch.Generator().manual_seed(808)
        basis = torch.linalg.qr(torch.randn((128, 16), generator=gen)).Q

        # Strictly disjoint replay episodes vs blind held-out probes
        replay_eps = [
            DreamReplayEpisode(f"rep_{i}", basis[:, i], basis[:, i + 4], source_tag="VERIFIED")
            for i in range(4)
        ] + [
            DreamReplayEpisode("unver_bad", basis[:, 15], basis[:, 14], source_tag="HYPOTHESIS")
        ]
        blind_probes = [
            BlindEvalProbe(f"prb_{i}", basis[:, i + 8], basis[:, i + 12])
            for i in range(2)
        ]

        # Seed the disjoint blind probes as pre-existing memories to detect sibling regression
        for pr in blind_probes:
            tori.holon.write_verified_episode(f"pre_{pr.probe_id}", pr.key, pr.expected_value, source_tag="VERIFIED")

        # Confirm assert_disjoint_splits catches both ID overlap and vector overlap
        with self.assertRaises(ValueError):
            assert_disjoint_splits(
                replay_eps, [BlindEvalProbe("rep_0", basis[:, 10], basis[:, 11])]
            )
        with self.assertRaises(ValueError):
            assert_disjoint_splits(
                replay_eps, [BlindEvalProbe("uniq_id", basis[:, 0].clone(), basis[:, 11])]
            )

        # Plant non-zero awake BF16 overlay delta & elevated sleep pressure
        tori.overlay.delta_w_bf16[0].fill_(0.05)
        tori.bilateral.homeostat.state.sleep_adenosine = 0.90
        tori.bilateral.homeostat.state.synaptic_thirst = 0.85

        dreamer = ShadowDreamVerifierNode(downscale_factor=0.985, rem_topk=2)
        evaluator = BlindExternalEvaluator(min_pass_cosine=0.90, max_regression_drop=0.02)

        rep_ok = dreamer.run_sleep_cycle(
            tori,
            replay_episodes=replay_eps,
            blind_probes=blind_probes,
            evaluator=evaluator,
            inject_corrupt_dream=False,
        )
        self.assertTrue(rep_ok.committed)
        self.assertEqual(rep_ok.replayed_verified_count, 4)
        self.assertEqual(rep_ok.rejected_unverified_count, 1)
        self.assertGreaterEqual(rep_ok.rem_hypotheses_staged, 1)
        self.assertGreaterEqual(rep_ok.consolidated_slots, 1)
        self.assertEqual(float(tori.overlay.delta_w_bf16.float().abs().max().item()), 0.0)
        self.assertLessEqual(tori.bilateral.homeostat.state.sleep_adenosine, 0.20)
        self.assertLessEqual(tori.bilateral.homeostat.state.synaptic_thirst, 0.25)
        self.assertTrue(tori.store.awake_mode)
        self.assertEqual(tori.store.awake_write_count, 0)

        # Planted corrupt dream -> rejected, < 1 ms rollback, EXACT 0.0-bit live drift!
        live_taps = tori.pool.nf4_taps_u32.clone()
        live_scales = tori.pool.scales_fp16.clone()
        live_w_out = tori.pool.w_out_scale_fp16.clone()
        live_holon_mat = tori.holon._matrix.clone()
        live_root = tori.store.live_root

        rep_bad = dreamer.run_sleep_cycle(
            tori,
            replay_episodes=replay_eps[:4],
            blind_probes=blind_probes,
            evaluator=evaluator,
            inject_corrupt_dream=True,
        )
        self.assertFalse(rep_bad.committed)
        self.assertLess(rep_bad.commit_or_rollback_ms, 1.0)
        self.assertEqual(rep_bad.merkle_root, live_root)
        self.assertTrue(torch.equal(tori.pool.nf4_taps_u32, live_taps))
        self.assertTrue(torch.equal(tori.pool.scales_fp16, live_scales))
        self.assertTrue(torch.equal(tori.pool.w_out_scale_fp16, live_w_out))
        self.assertTrue(torch.equal(tori.holon._matrix, live_holon_mat))
        self.assertTrue(tori.store.awake_mode)


if __name__ == "__main__":
    unittest.main()
