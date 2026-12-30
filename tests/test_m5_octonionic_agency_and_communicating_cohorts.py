# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Sprint M5 (Gate M-06): Octonionic agency, 64-area cohorts, (tr,det) switch, debt & OKHAM."""

from __future__ import annotations

import json
import threading
import unittest
from pathlib import Path

import torch

from mote import (
    MOTE_ACTIVE_BYTES,
    MOTE_QUIESCENT_BYTES,
    AreaPhasePortraitSwitch,
    DualSocketWhiteMatterFabric,
    FanoCallosalFrameSync,
    J3OctQutritState,
    SharedOperator64AreaCohort,
    Tier0L2ControlPlaneSpec,
    ToriMind,
    __version__,
    affine_shift_stretch_commutator,
    associator_gnw_ignition,
    classify_area_phase_portrait,
    compute_astra_future_obligation_debt,
    euler_binomial_wave_damper,
    okham_d2_scale_lock,
    okham_dual_band_homeostat,
    transverse_born_steer,
    transverse_steering_cmi_bits,
)
from mote.bilateral import BilateralHemisphereController
from mote.callosum import octonion_mul
from mote.column_engine import SparseMoteColumnPool, Tier0ControlPlane
from mote.cuda_kernels import build_and_load_sm86_lib
from mote.growth import GyrencephalicGrowthController
from mote.motivation import ToriMotivationalHomeostat
from mote.nf4 import AwakePlasticityOverlay
from mote.pkm_router import ProductKeyThalamicRouter

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestSprintM5OctonionicAgencyAndCohorts(unittest.TestCase):
    def test_01_lean_2_modules_21_theorems_and_immutable_byte_locks(self) -> None:
        self.assertGreaterEqual(tuple(int(p) for p in __version__.split(".")), (0, 5, 0))
        lock = json.loads((REPO_ROOT / "lean" / "MoteInvariants" / "SPEC_LOCK.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(lock["files"]), 2)
        self.assertGreaterEqual(sum(len(v) for v in lock["theorems"].values()), 21)
        self.assertEqual(len(lock["theorems"]["OctonionicAgencyAndCommunicatingCells.lean"]), 8)

        cp_spec = Tier0L2ControlPlaneSpec()
        self.assertEqual(MOTE_ACTIVE_BYTES, 8_192)
        self.assertEqual(MOTE_QUIESCENT_BYTES, 2_560)
        self.assertEqual(cp_spec.inter_areal_white_matter_bytes, 34_816)
        self.assertEqual(cp_spec.total_bytes, 837_632)
        self.assertTrue(cp_spec.is_valid())

        cp = Tier0ControlPlane(device="cpu", pin_l2=False)
        self.assertEqual(cp.nbytes, 837_632)
        self.assertEqual(cp.white_matter_raw.numel(), 34_816)
        self.assertEqual(tuple(cp.area_trace_det.shape), (64, 2))
        self.assertEqual(cp.area_trace_det.numel() * cp.area_trace_det.element_size(), 512)

        if torch.cuda.is_available():
            _, report = build_and_load_sm86_lib()
            self.assertTrue(report.zero_spills, f"Non-zero SM_86 spills: {report}")

    def test_02_shared_operator_64_area_cohorts_and_rank1_fabric_tracts(self) -> None:
        audit = SharedOperator64AreaCohort.parameter_compression_audit(n_areas=64, d_state=256, n_tracts=256)
        self.assertGreaterEqual(audit["compression_ratio"], 10.0)
        self.assertGreater(audit["compression_ratio"], 20.0)

        gen = torch.Generator(device="cpu").manual_seed(20261230)
        states = torch.randn((64, 16), generator=gen, dtype=torch.float64)
        states[32:] = -states[:32]
        self.assertLess(float(SharedOperator64AreaCohort.pooled_bottleneck_mean(states).abs().max().item()), 1e-13)

        cohort = SharedOperator64AreaCohort(n_areas=64, d_state=16, n_tracts=64, keep=0.90, gain=0.08, seed=2026)
        cur = cohort.step_cohort(states, steps=16)
        self.assertGreater(float((cur[:32] - cur[32:]).norm().item()), 0.5)

        pool = SparseMoteColumnPool(64, device="cpu", control_plane=Tier0ControlPlane(device="cpu", pin_l2=False), max_awake=16)
        pool.nf4_taps_u32[0].fill_(0x123456)
        bound = pool.bind_shared_cohort_template(0, torch.arange(1, 64, dtype=torch.int32))
        self.assertEqual(bound, 63)
        self.assertTrue(bool((pool.nf4_taps_u32[63] == 0x123456).all().item()))

        # Live loopback 16 B rank-1 tract scalar projection over Channel 0
        srv = DualSocketWhiteMatterFabric(host="127.0.0.1")
        cli = DualSocketWhiteMatterFabric(host="127.0.0.1")
        p0, p1 = srv.listen_ephemeral()
        t_acc = threading.Thread(target=srv.accept_pair, daemon=True)
        t_acc.start()
        try:
            cli.connect_pair(p0, p1)
            t_acc.join(timeout=2.0)
            q_err = cli.send_rank1_tract_ch0(src_area=17, dst_area=44, tract_id=7, scalar_proj=0.42, gain=0.08, tick=99)
            self.assertIsNone(q_err)
            msg = srv.recv_rank1_tract_ch0()
            self.assertEqual(msg["src_area"], 17)
            self.assertEqual(msg["dst_area"], 44)
            self.assertEqual(msg["tract_id"], 7)
            self.assertAlmostEqual(float(msg["scalar_proj"]), 0.42, places=6)
            self.assertAlmostEqual(float(msg["gain"]), 0.08, places=6)
            self.assertEqual(msg["tick"], 99)
        finally:
            cli.close()
            srv.close()

    def test_03_per_area_trace_det_6regime_switch_and_okham_euler_damper(self) -> None:
        cp = Tier0ControlPlane(device="cpu", pin_l2=False)
        sw = AreaPhasePortraitSwitch(cp.area_trace_det)
        self.assertEqual(sw.nbytes, 512)

        x0 = torch.tensor([1.0, 0.0], dtype=torch.float64)
        self.assertEqual(sw.set_area_regime(0, 0.0, 4.0), "CENTER")
        self.assertEqual(sw.set_area_regime(1, -1.0, 4.0), "ATTRACTING_SPIRAL")
        self.assertEqual(sw.set_area_regime(2, -3.0, 1.0), "ATTRACTING_NODE")
        self.assertEqual(sw.set_area_regime(3, 0.0, -2.0), "SADDLE")
        self.assertEqual(sw.set_area_regime(4, 0.8, 4.0), "REPELLING_SPIRAL")
        self.assertEqual(sw.set_area_regime(5, 3.0, 1.0), "REPELLING_NODE")
        self.assertEqual(classify_area_phase_portrait(0.0, -2.0), "SADDLE")

        _, mc = sw.step_cayley_midpoint(x0, 0, steps=120)
        _, masp = sw.step_cayley_midpoint(x0, 1, steps=120)
        _, mand = sw.step_cayley_midpoint(x0, 2, steps=120)
        _, msad = sw.step_cayley_midpoint(x0, 3, steps=120)
        _, mrsp = sw.step_cayley_midpoint(x0, 4, steps=200, nonlinear_cap=True)
        _, mrnd = sw.step_cayley_midpoint(x0, 5, steps=80)

        self.assertGreaterEqual(mc["sign_flips"], 2.0)
        self.assertLess(mc["energy_drift"], 1e-12)
        self.assertLess(masp["energy_end"], 0.1)
        self.assertLess(mand["energy_end"], 0.1)
        self.assertGreater(msad["energy_end"], 10.0)
        self.assertTrue(0.01 < mrsp["energy_end"] < 1.0)
        self.assertGreater(mrnd["energy_end"], 100.0)

        for sig in (0.25, 0.375, 0.5, 0.65, 0.8):
            lk = okham_d2_scale_lock(sig)
            self.assertLess(lk["identity_err"], 1e-13)
            if sig == 0.5:
                self.assertTrue(lk["balanced"])
        hb = okham_dual_band_homeostat(2.0, 0.5)
        self.assertLess(hb["identity_err"], 1e-13)
        self.assertLess(hb["ff_gain_mult"], 1.0)
        self.assertGreater(hb["fb_gain_mult"], 1.0)

        # K=32 Euler-binomial tail damping on eta(0.5 + 14.134725i) at N=192
        ns = torch.arange(1, 224, dtype=torch.float64)
        sgn = torch.where((ns.to(torch.int64) - 1) % 2 == 0, 1.0, -1.0).to(torch.complex128)
        terms = sgn * (ns.to(torch.complex128) ** (-(0.5 + 14.134725141734693j)))
        self.assertGreater(float(terms[:192].sum().abs().item()), 1e-2)
        self.assertLess(float(euler_binomial_wave_damper(terms, k_taps=32).abs().item()), 1e-7)

        gc = GyrencephalicGrowthController()
        gc._activity_hist = [0.35 + 0.02 * ((-1) ** i) for i in range(24)]
        self.assertTrue(0.30 < gc.damped_activity_baseline(k_taps=16) < 0.40)

    def test_04_astra_future_obligation_debt_and_shift_stretch_plasticity_gate(self) -> None:
        self.assertEqual(compute_astra_future_obligation_debt([1.0, 0.0, 0.0], tie2=False), 0.0)
        self.assertAlmostEqual(compute_astra_future_obligation_debt([0.5, 0.5, 0.0], tie2=True), 0.96, places=12)
        self.assertEqual(compute_astra_future_obligation_debt([0.5, 0.5, 0.0], tie2=False), 0.75)
        self.assertGreater(
            compute_astra_future_obligation_debt([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], tie2=False),
            compute_astra_future_obligation_debt([0.5, 0.5, 0.0], tie2=False),
        )

        router = ProductKeyThalamicRouter(device="cpu")
        gen = torch.Generator(device="cpu").manual_seed(77)
        for cid in range(256):
            sub = "a1_mgn_hearing" if cid < 32 else "v1_it_sc_vision" if cid < 80 else "diva_crus_vocal" if cid < 104 else "open_association_dmn"
            router.register_column(cid, torch.randn(126, generator=gen), subsystem=sub)
        dec, debt_v = router.route_query_with_debt(torch.randn(126, generator=gen), k_active=256)
        self.assertEqual(int(dec.vram_hit_ids.numel()), 256)
        self.assertGreaterEqual(debt_v, 0.0)

        h_skip = ToriMotivationalHomeostat()
        h_clean = ToriMotivationalHomeostat()
        out_skip = h_skip.step(candidate_probs=[0.5, 0.5, 0.0], lazy_collapse_skip=True)
        out_clean = h_clean.step(candidate_probs=[1.0, 0.0, 0.0], lazy_collapse_skip=False)
        self.assertAlmostEqual(out_skip.epistemic_debt, 0.96, places=12)
        self.assertLess(out_skip.homeostatic_rpe, out_clean.homeostatic_rpe)

        # Affine shift-stretch commutator plasticity gate
        x_in = torch.randn((32,), generator=gen, dtype=torch.float32)
        self.assertLess(float(affine_shift_stretch_commutator(x_in, 1.0, 0.7).abs().max().item()), 1e-6)
        self.assertLess(float((affine_shift_stretch_commutator(x_in, 1.5, 0.7) - 0.35).abs().max().item()), 1e-6)

        overlay = AwakePlasticityOverlay(max_awake=8, device="cpu")
        slots = torch.tensor([0], dtype=torch.int32)
        corr = torch.full((1, 256, 6), 0.05)
        res_flat = overlay.three_factor_step_shift_stretch_gated(slots, corr, 1.0, stretch_p=1.0, shift_b=0.7)
        self.assertFalse(bool(res_flat["applied"]))
        self.assertEqual(float(overlay.delta_w_bf16[0].float().abs().sum().item()), 0.0)

        res_curved = overlay.three_factor_step_shift_stretch_gated(slots, corr, 1.0, stretch_p=1.5, shift_b=0.7)
        self.assertTrue(bool(res_curved["applied"]))
        self.assertGreater(float(overlay.delta_w_bf16[0].float().abs().sum().item()), 0.0)

    def test_05_fano_3to7_callosal_sync_born_ysteering_associator_gnw_and_qutrit_tori(self) -> None:
        gen = torch.Generator(device="cpu").manual_seed(2026123020)
        # Batched 4,096 float64 8D octonion Degen norm + Artin alternativity
        u_o = torch.randn((4096, 8), generator=gen, dtype=torch.float64)
        v_o = torch.randn((4096, 8), generator=gen, dtype=torch.float64)
        norm_err = ((octonion_mul(u_o, v_o) ** 2).sum(-1) - (u_o ** 2).sum(-1) * (v_o ** 2).sum(-1)).abs()
        self.assertLess(float(norm_err.max().item()), 1e-10)
        artin_l = (octonion_mul(octonion_mul(u_o, u_o), v_o) - octonion_mul(u_o, octonion_mul(u_o, v_o))).abs().max()
        self.assertLess(float(artin_l.item()), 1e-10)

        # 96 B 3->7 Fano callosal wire sync + Killing metric
        eye8 = torch.eye(8, dtype=torch.float64)
        pkt = FanoCallosalFrameSync.pack_seed_packet(eye8[1], eye8[2], eye8[4], tick=42)
        self.assertEqual(len(pkt), 96)
        frame, rx_tick = FanoCallosalFrameSync.unpack_seed_packet(pkt)
        self.assertEqual(rx_tick, 42)
        kc = FanoCallosalFrameSync.verify_killing_metric(u_o[0], v_o[0], frame_7x8=frame)
        self.assertTrue(bool(kc["healthy"]))
        self.assertLess(float(kc["killing_err"]), 1e-12)

        # Transverse Y-steering & CMI
        p_grid = torch.linspace(0.0, 1.0, 101, dtype=torch.float64)
        st = transverse_born_steer(p_grid, 0.5)
        self.assertEqual(float(st["slack"][0].item()), 0.0)
        self.assertEqual(float(st["slack"][-1].item()), 0.0)
        self.assertAlmostEqual(float(st["slack"][50].item()), 0.5, places=14)
        self.assertLess(float((st["marginal"] - p_grid).abs().max().item()), 1e-14)
        self.assertGreater(transverse_steering_cmi_bits(0.75, 0.25), 0.10)
        self.assertEqual(transverse_steering_cmi_bits(0.5, 0.5), 0.0)

        # Associator GNW cut & rank-2 qutrit coherent negation
        self.assertEqual(float(associator_gnw_ignition(eye8[1], eye8[2], eye8[3])["associator_norm"].item()), 0.0)
        gnw3 = associator_gnw_ignition(eye8[1], eye8[2], eye8[4], threshold=1.0)
        self.assertAlmostEqual(float(gnw3["associator_norm"].item()), 2.0, places=12)
        self.assertTrue(bool(gnw3["gnw_ignited"].item()))

        qs = J3OctQutritState(diag=torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64), x12=eye8[1], x23=eye8[2], x13=eye8[4])
        r2 = qs.negate_rank2(2)
        self.assertLess(float((r2.x12 - eye8[1]).abs().max().item()), 1e-14)
        self.assertEqual(float(qs.project_rank1(0).coherence_norm_sq()), 0.0)
        self.assertEqual(float(r2.negate_rank2(1).coherence_norm_sq()), 0.0)

        # Bilateral controller + ToriMind end-to-end integration
        ctrl = BilateralHemisphereController(device_left="cpu", device_right="cpu")
        self.assertTrue(bool(ctrl.sync_fano_seeds()["healthy"]))

        mind = ToriMind(pool_capacity_motes=256, device="cpu")
        try:
            sync_res = mind.sync_callosal_fano_frame()
            self.assertTrue(bool(sync_res["healthy"]))
            self.assertEqual(sync_res["packet_bytes"], 96)
            ag = mind.deliberate_octonionic_agency(eye8[1], eye8[2], eye8[4], p_born=0.5, steer_bias=0.5, rule_out_branch=2)
            self.assertTrue(bool(ag["gnw"]["gnw_ignited"].item()))
            self.assertGreater(ag["preserved_coherence_sq"], 0.5)
            rep = mind.step_awake_tick()
            self.assertGreaterEqual(rep.epistemic_debt, 0.0)
            self.assertGreaterEqual(rep.gnw_associator_norm, 0.0)
            self.assertEqual(mind.control_plane.nbytes, 837_632)
        finally:
            mind.close()


if __name__ == "__main__":
    unittest.main()
