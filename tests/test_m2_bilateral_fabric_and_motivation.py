# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Sprint M2 (Gate M-03): Binary SeqLock, 16D syndrome, upgraded motivators & chunk-paced 5 Gbps QoS."""

from __future__ import annotations

import threading
import time
import unittest

import torch

from mote.bilateral import BilateralHemisphereController
from mote.callosum import CallosumSeqLock
from mote.fabric import DualSocketWhiteMatterFabric
from mote.motivation import (
    ToriMotivationalHomeostat,
    compute_empowerment_bits,
    goldilocks_zpd_weight,
)


class TestSprintM2BilateralFabricAndMotivation(unittest.TestCase):
    def test_01_binary_seqlock_crc32_high_tick_and_100k_polls(self) -> None:
        lock = CallosumSeqLock(pin_memory=torch.cuda.is_available())
        self.assertEqual(lock.nbytes, 64)

        # Regression: CRC32 remains exact even at tick > 100M (where float32 checksum goes blind!)
        snap_hi = lock.publish(
            su2_chord=(1.0, 0.0, 0.0, 0.0),
            sigma_bilat=0.05,
            orthant_mask=0x0F0F,
            helmholtz_consonance=0.8,
            helmholtz_dissonance=0.2,
            motivator_urgency=0.3,
            tick=100_000_001,
        )
        self.assertEqual(snap_hi.tick, 100_000_001)
        self.assertTrue(snap_hi.is_valid())
        # Corrupting sigma_bilat by 0.01 MUST fail CRC32 even at tick 100M!
        tampered = type(snap_hi)(**{**snap_hi.__dict__, "sigma_bilat": 0.06})
        self.assertFalse(tampered.is_valid())

        stop = threading.Event()
        bad_snapshots = []

        def writer() -> None:
            tick = 0
            while not stop.is_set():
                tick += 1
                ang = tick * 0.01
                chord = (
                    float(torch.cos(torch.tensor(ang)).item()),
                    float(torch.sin(torch.tensor(ang)).item()),
                    0.0,
                    0.0,
                )
                lock.publish(
                    su2_chord=chord,
                    sigma_bilat=0.05,
                    orthant_mask=(tick & 0xFFFF),
                    helmholtz_consonance=0.8,
                    helmholtz_dissonance=0.2,
                    motivator_urgency=0.3,
                    tick=tick,
                )
                time.sleep(0.0005)

        t = threading.Thread(target=writer, daemon=True)
        t.start()
        try:
            for _ in range(100_000):
                snap = lock.read_watch()
                if snap is not None and not snap.is_valid():
                    bad_snapshots.append(snap)
        finally:
            stop.set()
            t.join(timeout=2.0)

        self.assertEqual(len(bad_snapshots), 0)
        self.assertEqual(lock.torn_checksum_failures, 0)
        self.assertGreater(lock.accepted_reads, 10_000)

    def test_02_upgraded_motivators_anti_farming_empowerment_hysteresis_and_patience(self) -> None:
        hm = ToriMotivationalHomeostat()

        # Goldilocks ~85% ZPD peaks near 0.1587, zero at endpoints
        self.assertEqual(goldilocks_zpd_weight(0.0), 0.0)
        self.assertEqual(goldilocks_zpd_weight(1.0), 0.0)
        self.assertGreater(goldilocks_zpd_weight(0.16), goldilocks_zpd_weight(0.80))

        # Sensorimotor empowerment: zero on uncontrollable noise (J=0), positive on controllable tract
        self.assertEqual(compute_empowerment_bits(torch.zeros(8, 14)), 0.0)
        j_ctrl = torch.zeros(8, 14)
        j_ctrl[:4, :4] = torch.eye(4) * 0.8
        self.assertGreater(compute_empowerment_bits(j_ctrl, residual_var=0.05), 1.0)

        # Anti-self-sabotage check: inflating error from 0.2 -> 0.9 gives NEGATIVE lp_clean!
        for _ in range(40):
            hm.step(dt=0.1, area_idx=3, pred_error=0.2)
        sab = hm.step(dt=0.5, area_idx=3, pred_error=0.9)
        self.assertLess(sab.learning_progress, 0.0)

        # Ostrich check: switching to a blank quiet area (sigma=0) gives ZERO epistemic_resolution_rpe!
        hm.step(dt=0.1, area_idx=7, sigma_bilat=0.8, stim_energy=1.0)
        avert = hm.step(dt=0.1, area_idx=9, sigma_bilat=0.0, stim_energy=0.0)
        self.assertEqual(avert.epistemic_resolution_rpe, 0.0)

        # Anti-pestering exponential backoff: 15s -> 30s -> 60s
        self.assertAlmostEqual(hm.register_unanswered_solicitation(), 15.0)
        self.assertAlmostEqual(hm.register_unanswered_solicitation(), 30.0)
        self.assertAlmostEqual(hm.register_unanswered_solicitation(), 60.0)
        self.assertFalse(hm.step(dt=0.025, human_speaking=False).can_solicit_social)

        # Schmitt-trigger sleep hysteresis prevents 20 Hz chatter
        hm.state.sleep_adenosine = 0.86
        r_enter = hm.step(dt=0.025, sleeping=False)
        self.assertEqual(r_enter.recommended_mode, "REST_CONSOLIDATE")
        hm.state.sleep_adenosine = 0.50
        r_hold = hm.step(dt=0.025, sleeping=True, nrem_epoch_finished=False)
        self.assertEqual(r_hold.recommended_mode, "REST_CONSOLIDATE")

        # Metabolic/thermal throttle protects hardware while preserving sensory/vocal floors (128 >= 104)
        hm.state.in_sleep_consolidate = False
        hm.state.sleep_adenosine = 0.1
        hm.state.body_temp_c = 83.0  # > 68 C deadband
        r_hot = hm.step(dt=0.025)
        self.assertEqual(r_hot.recommended_mode, "METABOLIC_THROTTLE")
        self.assertEqual(r_hot.k_active_budget, 128)

    def test_03_bilateral_16d_syndrome_scoped_reset_and_chunked_fabric(self) -> None:
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        ctrl = BilateralHemisphereController(
            device_left=dev, device_right=dev, syndrome_threshold=0.15
        )
        gen = torch.Generator().manual_seed(11)
        base = torch.randn(32, 4, generator=gen)
        base = base / base.norm(dim=-1, keepdim=True).clamp_min(1e-6)

        r_ok = ctrl.step(base, base, area_idx=5, pred_error=0.2, action_made_progress=True)
        self.assertIsNone(r_ok.question)
        self.assertEqual(ctrl.hemispheric_d_base(0.5), (0.5 + 5.0 / 64.0, 0.5))

        corrupt = base.clone()
        corrupt[:, 1] = -corrupt[:, 1]
        corrupt[:, 2] += 0.6
        corrupt = corrupt / corrupt.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        r_bad = ctrl.step(base, corrupt, area_idx=5, pred_error=0.5, action_made_progress=False)
        self.assertIsNotNone(r_bad.question)

        # Topographic STN brake mutes vocal area 12 without freezing area 2
        ctrl.opal.set_stn_brake(12, 1.0)
        gated = ctrl.opal.gate_areas(torch.ones(64), da=0.6)
        self.assertEqual(float(gated[12].item()), 0.0)
        self.assertGreater(float(gated[2].item()), 0.4)

        # Area-scoped astrocyte loop-break relaxes area 1 without wiping area 2!
        ctrl.opal.d1_go[1] = 4.0
        ctrl.opal.d1_go[2] = 4.0
        fired = False
        for _ in range(30):
            step_r = ctrl.step(base, base, dt=0.2, area_idx=1, pred_error=0.4, action_made_progress=False)
            if step_r.ahp_reset_fired:
                fired = True
                break
        self.assertTrue(fired)
        self.assertLess(float(ctrl.opal.d1_go[1].item()), 3.5)
        self.assertGreater(float(ctrl.opal.d1_go[2].item()), 3.95)

        # Chunk-paced dual-socket 5 Gbps QoS RTT check
        server = DualSocketWhiteMatterFabric(host="127.0.0.1", ch1_cap_mb_s=350.0, min_dwell_ticks=10)
        port0, port1 = server.listen_ephemeral()
        client = DualSocketWhiteMatterFabric(host="127.0.0.1", ch1_cap_mb_s=350.0, min_dwell_ticks=10)
        done = threading.Event()
        errors = []

        def srv_loop() -> None:
            try:
                server.accept_pair()

                def drain_ch1() -> None:
                    while not done.is_set():
                        try:
                            server.recv_dma_ch1()
                        except (OSError, ConnectionError):
                            break

                threading.Thread(target=drain_ch1, daemon=True).start()
                while not done.is_set():
                    try:
                        p = server.recv_wave_ch0()
                        server.send_wave_ch0(p)
                    except (OSError, ConnectionError):
                        break
            except Exception as exc:
                errors.append(exc)

        ts = threading.Thread(target=srv_loop, daemon=True)
        ts.start()
        try:
            client.connect_pair(port0, port1)
            bulk_payload = bytes(128 * 1024)

            def push_ch1() -> None:
                for i in range(25):
                    if done.is_set():
                        break
                    client.send_dma_ch1(bulk_payload, col_id=i, tick=0)

            tb = threading.Thread(target=push_ch1, daemon=True)
            tb.start()

            rtts_ms = []
            wave_payload = bytes(1024)
            for _ in range(80):
                t0 = time.perf_counter()
                self.assertIsNone(client.send_wave_ch0(wave_payload))
                self.assertEqual(len(client.recv_wave_ch0()), len(wave_payload))
                rtts_ms.append((time.perf_counter() - t0) * 1000.0)
            tb.join(timeout=3.0)

            rtts_ms.sort()
            self.assertLess(rtts_ms[int(0.99 * (len(rtts_ms) - 1))], 0.8)
            self.assertFalse(client.dwell.can_evict(0, current_tick=5))
            self.assertTrue(client.dwell.can_evict(0, current_tick=10))
        finally:
            done.set()
            client.close()
            server.close()
            ts.join(timeout=2.0)
        self.assertEqual(len(errors), 0)
        self.assertEqual(client.send_wave_ch0(b"ping").why_syndrome, "remote_lobe_offline")


if __name__ == "__main__":
    unittest.main()
