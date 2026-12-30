# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Gate B-04 & B-05 verification suite for Mote v0.7.0 (Sprints B4–B5)."""

from __future__ import annotations

import json
import statistics
import unittest

import torch

from mote import (
    CANONICAL_PHONEME_GESTURES_12DOF,
    MOTE_ACTIVE_BYTES,
    MOTE_QUIESCENT_BYTES,
    WHITE_MATTER_TOTAL_BYTES,
    CoarticulationMassSpringFilter,
    DifferentiableVocalTract12DOF,
    KellyLochbaumVocalWaveguide12DOF,
    LightweightNLMSAEC,
    Phase1BilateralClusterRunner,
    Phase1ClusterConfig,
    PipeWireDuplexAudioAdapter,
    RightHemisphereCompanionService,
    Tier0L2ControlPlaneSpec,
    ToriBrainObservatory,
    ToriMind,
    V4L2CameraAdapter,
    VirtualSidetoneAndCochlearEars,
    VocalBabblingCurriculum,
    VocalTractPlantSpec,
    probe_phase1_io_devices,
    run_live_device_selftest,
    run_neonatal_to_first_words_smoke_benchmark,
)
from mote.pkm_router import deflate_mote_to_quiescent_2560b, pack_mote_header_128b


class TestB4B5VoiceClusterAndObservatory(unittest.TestCase):
    def test_01_b4_kelly_lochbaum_16_plus_4_tube_phonemes_and_passive_stability(self) -> None:
        # Locked byte budgets remain untouched
        cp_spec = Tier0L2ControlPlaneSpec()
        self.assertEqual(MOTE_ACTIVE_BYTES, 8_192)
        self.assertEqual(MOTE_QUIESCENT_BYTES, 2_560)
        self.assertEqual(cp_spec.inter_areal_white_matter_bytes, WHITE_MATTER_TOTAL_BYTES)
        self.assertEqual(cp_spec.total_bytes, 837_632)

        spec = VocalTractPlantSpec(active_backend="kelly_lochbaum_1d_v2")
        ears = VirtualSidetoneAndCochlearEars(spec=spec, seed=19)

        def _render_phoneme(name: str, frames: int = 8) -> tuple[torch.Tensor, float]:
            vt = DifferentiableVocalTract12DOF(spec=spec, seed=19)
            u = CANONICAL_PHONEME_GESTURES_12DOF[name]
            pcms = [vt.synthesize_frame(u, g_spk=True) for _ in range(frames)]
            p_oral = vt._kelly_lochbaum.intraoral_pressure
            return torch.cat(pcms, dim=0), p_oral

        pcm_a, _ = _render_phoneme("a")
        pcm_i, _ = _render_phoneme("i")
        pcm_u, _ = _render_phoneme("u")
        pcm_m, p_m = _render_phoneme("m")
        pcm_s, _ = _render_phoneme("s")
        pcm_p_hold, p_p = _render_phoneme("p")

        # Distinct cochlear envelopes across vowels /a/, /i/, /u/
        env_a = ears.cochlear_envelope(pcm_a[-600:])
        env_i = ears.cochlear_envelope(pcm_i[-600:])
        env_u = ears.cochlear_envelope(pcm_u[-600:])
        cos_ai = float((env_a * env_i).sum().item()) / max(1e-8, float(env_a.norm().item() * env_i.norm().item()))
        cos_au = float((env_a * env_u).sum().item()) / max(1e-8, float(env_a.norm().item() * env_u.norm().item()))
        cos_iu = float((env_i * env_u).sum().item()) / max(1e-8, float(env_i.norm().item() * env_u.norm().item()))
        self.assertLess(cos_ai, 0.96)
        self.assertLess(cos_au, 0.96)
        self.assertLess(cos_iu, 0.96)

        # Plosive /p/ builds intra-oral pressure behind closed lips; nasal /m/ vents cleanly through velum
        self.assertGreater(p_p, 0.45)
        self.assertLess(p_m, 0.10)

        # Plosive /p/ release burst carries higher peak transient energy than closed hold
        vt_rel = DifferentiableVocalTract12DOF(spec=spec, seed=29)
        hold_frames = [vt_rel.synthesize_frame(CANONICAL_PHONEME_GESTURES_12DOF["p"], g_spk=True) for _ in range(5)]
        rel_frames = [vt_rel.synthesize_frame(CANONICAL_PHONEME_GESTURES_12DOF["a"], g_spk=True) for _ in range(3)]
        self.assertGreater(float(rel_frames[0].abs().max().item()), float(hold_frames[-1].abs().mean().item()))

        # Fricative /s/ dominates upper cochlear bands vs low-frequency nasal murmur /m/
        env_s = ears.cochlear_envelope(pcm_s[-600:])
        env_m = ears.cochlear_envelope(pcm_m[-600:])
        hi_ratio_s = float(env_s[14:].sum().item()) / max(1e-8, float(env_s.sum().item()))
        hi_ratio_m = float(env_m[14:].sum().item()) / max(1e-8, float(env_m.sum().item()))
        self.assertGreater(hi_ratio_s, hi_ratio_m)

        # Passive stability under 40 ticks of random extreme [-1, 1] jumps
        wg = KellyLochbaumVocalWaveguide12DOF(seed=123)
        gen = torch.Generator().manual_seed(456)
        for _ in range(40):
            u_rand = (torch.rand((12,), generator=gen) * 2.0 - 1.0)
            f = wg.synthesize_frame(u_rand, g_spk=True)
            self.assertEqual(tuple(f.shape), (600,))
            self.assertTrue(bool(torch.isfinite(f).all().item()))
            self.assertLessEqual(float(f.abs().max().item()), 1.0)

    def test_02_b4_coarticulation_smooth_cv_transitions_and_diva_22ms_babbling_imitation(self) -> None:
        filt = CoarticulationMassSpringFilter(dof=12, tau_ms=24.0)
        filt.reset(torch.full((12,), -1.0))
        target = torch.full((12,), 1.0)
        prev = filt.pos.clone()
        for _ in range(10):
            cur, _ = filt.step(target, 0.010)
            # Monotonic critically damped approach (zero overshoot!)
            self.assertTrue(bool((cur >= prev - 1e-6).all().item()))
            self.assertTrue(bool((cur <= 1.0001).all().item()))
            prev = cur

        # Smooth coarticulated /p/->/a/ and /m/->/i/ transitions (no sharp frame-edge click)
        spec = VocalTractPlantSpec(active_backend="kelly_lochbaum_1d_v2")
        for c_name, v_name in (("p", "a"), ("m", "i")):
            vt = DifferentiableVocalTract12DOF(spec=spec, seed=42)
            frames = [vt.synthesize_frame(CANONICAL_PHONEME_GESTURES_12DOF[c_name], g_spk=True) for _ in range(3)]
            frames += [vt.synthesize_frame(CANONICAL_PHONEME_GESTURES_12DOF[v_name], g_spk=True) for _ in range(4)]
            full = torch.cat(frames, dim=0)
            self.assertTrue(bool(torch.isfinite(full).all().item()))
            # Sample-to-sample jump across frame boundary stays bounded inside continuous range
            boundary_step = float(abs(full[1800] - full[1799]).item())
            self.assertLess(boundary_step, 0.85)

        # Babbling mechanism: silence yields 0.0 LP curiosity; voiced babbling lowers 22 ms sidetone error
        bab_silent = VocalBabblingCurriculum(seed=11)
        for _ in range(6):
            rs = bab_silent.run_babble_step(CANONICAL_PHONEME_GESTURES_12DOF["a"], g_spk=False)
            self.assertEqual(rs.lp_curiosity, 0.0)

        bab = VocalBabblingCurriculum(seed=77)
        errs = []
        for _ in range(24):
            r = bab.run_babble_step(CANONICAL_PHONEME_GESTURES_12DOF["a"], g_spk=True)
            if r.forward_error > 0.0:
                errs.append(r.forward_error)
        self.assertGreater(len(errs), 10)
        self.assertLess(errs[-1], errs[0] * 0.45)

        # Imitation mechanism reduces cochlear formant error toward target vowel /i/
        vt_tgt = DifferentiableVocalTract12DOF(spec=spec, seed=91)
        ears_tgt = VirtualSidetoneAndCochlearEars(spec=spec, seed=91)
        for _ in range(6):
            pcm_t = vt_tgt.synthesize_frame(CANONICAL_PHONEME_GESTURES_12DOF["i"], g_spk=True)
        target_env = ears_tgt.cochlear_envelope(pcm_t)
        bab_im = VocalBabblingCurriculum(seed=91)
        err_start, err_end = bab_im.imitate_target(target_env, steps=28)
        self.assertLess(err_end, err_start)

    def test_03_b5_live_devices_probe_duplex_audio_nlms_aec_and_v4l2_fallback(self) -> None:
        probe = probe_phase1_io_devices()
        self.assertIsInstance(probe.pipewire_ready, bool)
        self.assertIsInstance(probe.camera_ready, bool)

        # Direct NLMS AEC > 10 dB echo cancellation check
        aec = LightweightNLMSAEC(n_taps=64, mu=0.35)
        gen = torch.Generator().manual_seed(5)
        in_e, out_e = 0.0, 0.0
        for t in range(12):
            spk = torch.randn((600,), generator=gen) * 0.5
            bleed = torch.roll(spk, shifts=8) * 0.6
            bleed[:8] = 0.0
            cleaned = aec.cancel_frame(bleed, spk)
            if t >= 4:
                in_e += float((bleed * bleed).sum().item())
                out_e += float((cleaned * cleaned).sum().item())
        erle_db = 10.0 * torch.log10(torch.tensor(in_e / max(1e-12, out_e))).item()
        self.assertGreater(erle_db, 10.0)

        # Synthetic duplex audio round-trip & graceful unplugged V4L2 fallback
        audio = PipeWireDuplexAudioAdapter(mode="synthetic", enable_software_aec=False)
        sample = torch.linspace(-0.5, 0.5, 600)
        audio.write_speaker_frame(sample)
        popped = audio.pop_captured_speaker_frame()
        self.assertIsNotNone(popped)
        audio.push_synthetic_mic_frame(sample)
        mic = audio.read_mic_frame()
        self.assertLess(float((mic - sample).abs().max().item()), 1e-6)
        audio.close()

        cam_missing = V4L2CameraAdapter(device_path="/dev/video99", mode="v4l2")
        frame_miss, q_miss = cam_missing.read_frame(tick=3)
        self.assertEqual(tuple(frame_miss.shape), (256, 256, 3))
        self.assertIsNotNone(q_miss)
        assert q_miss is not None
        self.assertEqual(q_miss.why_syndrome, "camera_device_unplugged")
        cam_missing.close()

        # Full synthetic self-test
        st = run_live_device_selftest(ticks=12)
        self.assertEqual(st["frame_samples"], 600)
        self.assertGreater(float(st["aec_erle_db"]), 10.0)
        self.assertTrue(bool(st["self_vocal_detected"]))
        self.assertTrue(bool(st["other_agent_detected"]))

    def test_04_b5_phase1_bilateral_cluster_runner_ch0_fano_sync_ch1_dma_and_fallback(self) -> None:
        tori = ToriMind(pool_capacity_motes=256, device="cpu")
        self.addCleanup(tori.close)
        tori.assign_canonical_64_areas()

        cfg = Phase1ClusterConfig.for_loopback_test()
        companion = RightHemisphereCompanionService(cfg, pool_capacity_motes=64, device="cpu")
        p0, p1 = companion.start_background()
        runner = Phase1BilateralClusterRunner(tori, cfg)
        try:
            self.assertTrue(runner.connect_or_fallback(p0, p1))
            self.assertFalse(runner.fallback_single_pc)

            fano = runner.sync_fano_frame()
            self.assertTrue(bool(fano["synced"]))
            self.assertEqual(fano["packet_bytes"], 96)
            self.assertLess(float(fano["ortho_err"]), 1e-10)
            self.assertLess(float(fano["lagrange_err"]), 1e-10)

            for t in range(20):
                cs = runner.step_cluster_tick(want_to_speak=(t == 5))
                self.assertTrue(cs.remote_used)
                self.assertTrue(cs.remote_snapshot_valid)
            self.assertEqual(runner.torn_reads, 0)
            self.assertLess(statistics.median(runner.ch0_rtts_ms), 0.8)

            # Chunk-paced Ch1 quiescent 2,560 B Mote slab replication
            hdr = pack_mote_header_128b(
                scales_fp16=torch.full((8,), 0.25, dtype=torch.float16),
                w_out_scale_fp16=1.0,
                omega_mean=1.0,
                area_id=12,
                archetype=0,
                generation=0,
            )
            blob_2560 = deflate_mote_to_quiescent_2560b(
                torch.zeros((256, 4)), hdr, torch.zeros((1408,), dtype=torch.uint8)
            )
            self.assertIsNone(runner.replicate_quiescent_slab_ch1(blob_2560, col_id=7))
            # Allow daemon thread brief window to receive Ch1 packet
            import time

            for _ in range(40):
                if len(companion.received_ch1_blobs) >= 1:
                    break
                time.sleep(0.01)
            self.assertEqual(len(companion.received_ch1_blobs), 1)
            self.assertEqual(len(companion.received_ch1_blobs[0]), 2_560)

            # Stop companion -> next tick MUST fall back gracefully to single-PC mode with EpistemicQuestion
            companion.stop()
            cs_fb = runner.step_cluster_tick(want_to_speak=False)
            self.assertTrue(cs_fb.fallback_active)
            self.assertFalse(cs_fb.remote_used)
        finally:
            runner.close()
            companion.stop()

    def test_05_b5_64_area_brain_observatory_snapshot_json_and_ascii_dashboard(self) -> None:
        tori = ToriMind(pool_capacity_motes=256, device="cpu")
        self.addCleanup(tori.close)
        tori.assign_canonical_64_areas()
        rep = tori.step_awake_tick(want_to_speak=False)

        obs = ToriBrainObservatory()
        snap = obs.capture_snapshot(tori, last_report=rep)
        self.assertEqual(snap.subsystems_live, 8)
        self.assertEqual(len(snap.areas), 64)
        self.assertEqual(snap.awake_nvme_writes, 0)

        payload = obs.to_json_dict(snap)
        encoded = json.dumps(payload)
        self.assertIn("V1_foveal", encoded)
        self.assertIn("Spinocerebellar_seed", encoded)

        dash = obs.render_ascii_dashboard(snap)
        self.assertIn("Tori Brain Observatory", dash)
        self.assertIn("Subsystems: 8/8", dash)
        self.assertIn("Callosum:", dash)

    def test_06_b5_end_to_end_neonatal_to_first_words_smoke_benchmark_zero_prebaked_state(self) -> None:
        res = run_neonatal_to_first_words_smoke_benchmark(seed=2026)
        self.assertTrue(bool(res["connected_hr"]))
        self.assertTrue(bool(res["fano_synced"]))
        self.assertEqual(res["torn_reads"], 0)
        self.assertLess(float(res["babble_err_end"]), float(res["babble_err_start"]))
        self.assertEqual(res["entity_enrolled"], "caregiver_smoke")
        self.assertTrue(bool(res["first_word_verified"]))
        self.assertTrue(bool(res["world_echo_verified"]))
        self.assertTrue(bool(res["sleep_committed"]))
        self.assertEqual(res["subsystems_live"], 8)
        self.assertEqual(res["areas_observed"], 64)
        self.assertEqual(res["awake_nvme_writes"], 0)


if __name__ == "__main__":
    unittest.main()
