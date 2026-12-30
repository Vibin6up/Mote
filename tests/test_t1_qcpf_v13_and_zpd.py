# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Stage 3 tests: QCPF v1.3.0 Module 21 (3/30 Lean) & Universal multi-tier ZPD DAG compiler."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch

from mote.tori import ToriMind
from mote.witness_jspace import (
    CHARTRES_12_CYCLE,
    GNW_WITNESS_AREA_IDS,
    GNW_WITNESS_AREA_NAMES,
    UNSOLD_WARP32_SHELL_SIZES,
    ComovingNowSkewPadeBuffer,
    MassPoint3,
    a2_hex_slice_from_cuboctahedral,
    anisotropic_ising_kz_laminar_shunt,
    causal_111_sheet_step,
    chartres_next_shell,
    cuboctahedral_13_basis,
    decompose_jspace_cone_triad,
    dehaene_j_prime_project,
    kronecker_pack_signed_poly,
    kronecker_unpack_signed_poly,
    lee_yang_callosal_commitment_split,
    project_reward_orthogonal_witness,
    score_geometric_fork_or_flow,
    unsold_warp32_core_torque_shield,
)
from mote.zpd_curriculum import (
    TIER_A_CARTRIDGE_SCHEMAS,
    TIER_B_MOUNT_SPECS,
    LicensePolicyViolationError,
    UniversalZPDCurriculumScheduler,
    ZPDCartridgeManifest,
    ZPDCycleError,
    ZPDNode,
    build_tier_a_seed_spine,
    load_tier_b_pinned_mount,
    load_zpd_manifest_file,
    tarjan_scc_and_toposort,
    validate_cartridge_license_and_source,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestT1QCPFv13Module21(unittest.TestCase):
    def test_01_lean_spec_lock_3_modules_30_theorems(self) -> None:
        spec_path = REPO_ROOT / "lean" / "MoteInvariants" / "SPEC_LOCK.json"
        lock = json.loads(spec_path.read_text(encoding="utf-8"))
        self.assertEqual(lock["package"], "MoteInvariants")
        self.assertFalse(lock["mathlib"])
        self.assertGreaterEqual(len(lock["files"]), 3)
        total_thms = sum(len(v) for v in lock["theorems"].values())
        self.assertGreaterEqual(total_thms, 30)
        self.assertEqual(len(lock["theorems"]["IsingLayerJSpaceAndWitnessShells.lean"]), 9)
        for fname, expected_sha in lock["files"].items():
            fpath = REPO_ROOT / "lean" / "MoteInvariants" / fname
            actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, expected_sha, msg=f"SHA-256 mismatch for {fname}")
            code_lines = [ln for ln in fpath.read_text(encoding="utf-8").splitlines() if not ln.lstrip().startswith("--")]
            src = "\n".join(code_lines)
            self.assertNotIn("sorry", src)
            self.assertNotIn("admit", src)
            self.assertNotIn("axiom ", src)

    def test_02_ising_kz_laminar_shunt_and_causal_111_sheet(self) -> None:
        stack = torch.randn(4, 8, 8)
        sub = anisotropic_ising_kz_laminar_shunt(stack, beta=0.30, k_z=0.0)
        sup = anisotropic_ising_kz_laminar_shunt(stack, beta=0.30, k_z=1.0)
        self.assertTrue(sub["in_onsager_gap"])
        self.assertEqual(sub["regime"], "SUBCRITICAL_2D_LAMINAR")
        self.assertEqual(sup["regime"], "SUPERCRITICAL_3D_COUPLED")
        self.assertEqual(sub["kummer_involution_err"], 0.0)
        self.assertTrue(torch.allclose(sub["sheets"], stack))

        sheet = torch.randn(6, 6, 6)
        stepped, lip = causal_111_sheet_step(sheet, (0.30, 0.30, 0.30))
        self.assertAlmostEqual(lip, 0.90, places=6)
        self.assertLessEqual(float(stepped.abs().max().item()), float(sheet.abs().max().item()) * lip + 1e-5)
        with self.assertRaises(ValueError):
            causal_111_sheet_step(sheet, (0.4, 0.4, 0.3))

    def test_03_kronecker_signed_poly_roundtrip(self) -> None:
        coeffs = [-128, -42, -1, 0, 1, 17, 127, -3]
        word = kronecker_pack_signed_poly(coeffs, bits_per_slot=8)
        unpacked = kronecker_unpack_signed_poly(word, len(coeffs), bits_per_slot=8)
        self.assertEqual(unpacked, coeffs)
        with self.assertRaises(ValueError):
            kronecker_pack_signed_poly([128], bits_per_slot=8)

    def test_04_lee_yang_callosal_commitment_split_vs_bernstein(self) -> None:
        # Anti-phase harmonic bands: mean is IDENTICAL (0), parity gap is strictly > 0!
        v = torch.tensor([1.0, 0.0, 0.0, 0.0])
        hl_16 = torch.cat([v, -v, v, -v])
        hr_16 = torch.cat([-v, v, -v, v])
        res = lee_yang_callosal_commitment_split(hl_16, hr_16)
        self.assertAlmostEqual(res["bernstein_gap"], 0.0, places=6)
        self.assertAlmostEqual(res["zero_mode_m"], 0.0, places=6)
        self.assertGreater(res["lee_yang_parity_gap"], 7.9)

    def test_05_fork_vs_flow_unsold_warp32_and_cuboctahedral_13(self) -> None:
        fork = score_geometric_fork_or_flow([0.4, -0.3], degree=2, beta=1.0)
        flow = score_geometric_fork_or_flow([0.4, -0.3, 0.2, 0.1, -0.5, 0.2, 0.3], degree=7, beta=1.0)
        self.assertEqual(fork["mode"], "ROLLOUT_REWIND_LOG_SUM")
        self.assertEqual(flow["mode"], "MP_2S_FIRST_ORDER_FLOW")
        self.assertEqual(flow["effective_cut"], 6)

        self.assertEqual(sum(UNSOLD_WARP32_SHELL_SIZES), 32)
        spinors = torch.randn(32, 4)
        # Constant uniform drift torque across all 32 warp lanes
        drift = torch.tensor([1.5, -0.8, 2.2]).repeat(32, 1)
        shielded, info = unsold_warp32_core_torque_shield(spinors, drift, filled_l_max=1)
        self.assertEqual(int(info["core_lanes_shielded"]), 8)  # 2 + 6
        self.assertEqual(int(info["valence_lanes_free"]), 24)  # 10 + 14
        self.assertAlmostEqual(info["core_net_torque_norm"], 0.0, places=5)
        self.assertGreater(info["valence_net_torque_norm"], 10.0)
        self.assertEqual(float(shielded[:8].abs().max().item()), 0.0)

        b13 = cuboctahedral_13_basis()
        self.assertEqual(tuple(b13.shape), (13, 3))
        gram = b13.T @ b13
        self.assertTrue(torch.allclose(gram, 8.0 * torch.eye(3, dtype=torch.float64), atol=1e-12))
        a2 = a2_hex_slice_from_cuboctahedral(b13)
        self.assertEqual(tuple(a2.shape), (7, 3))
        self.assertTrue(torch.allclose(a2.sum(dim=-1), torch.zeros(7, dtype=torch.float64), atol=1e-12))

    def test_06_dehaene_jspace_cone_triad_steiner_witness_and_now_buffer(self) -> None:
        self.assertEqual(len(GNW_WITNESS_AREA_IDS), len(GNW_WITNESS_AREA_NAMES))
        self.assertEqual(len(GNW_WITNESS_AREA_IDS), 8)
        self.assertTrue(all(0 <= a < 64 for a in GNW_WITNESS_AREA_IDS))

        w = torch.randn(10, 6, dtype=torch.float64)
        x = torch.randn(6, dtype=torch.float64)
        c_vec = torch.full((6,), 3.7, dtype=torch.float64)
        p0 = dehaene_j_prime_project(w, x)
        p1 = dehaene_j_prime_project(w, x + c_vec)
        # Centered unembedding annihilates common-mode additive shift along w? Wait: verify c*1 on w
        w_shifted = w + 5.2 * torch.ones(1, 6, dtype=torch.float64)
        self.assertTrue(torch.allclose(p0, dehaene_j_prime_project(w_shifted, x), atol=1e-12))
        _ = p1

        basis16 = torch.randn(16, 8, dtype=torch.float64)
        g_dir = torch.randn(8, dtype=torch.float64)
        x8 = torch.randn(8, dtype=torch.float64)
        jc, gg, ra, alphas = decompose_jspace_cone_triad(x8, basis16, g_dir)
        self.assertTrue((alphas >= 0.0).all())
        self.assertTrue(torch.allclose(jc + gg + ra, x8, atol=1e-12))

        m1, m2, m3 = MassPoint3(1.0, 1.0, 2.0, 0.0), MassPoint3(2.0, 4.0, -2.0, 6.0), MassPoint3(3.0, -3.0, 6.0, 3.0)
        self.assertEqual(m1.combine(m2).combine(m3), m1.combine(m2.combine(m3)))
        self.assertEqual(m1.combine(MassPoint3.zero()), m1)

        q_w = torch.tensor([1.0, 2.0, -1.0, 0.5], dtype=torch.float64)
        xi = torch.tensor([0.3, -0.7, 1.2, 2.0], dtype=torch.float64)
        xi_orth = project_reward_orthogonal_witness(q_w, xi)
        self.assertAlmostEqual(float((q_w * (q_w + xi_orth)).sum().item()), float((q_w * q_w).sum().item()), places=12)

        buf = ComovingNowSkewPadeBuffer(n_modes=8, gamma_exit=0.35)
        init_v = torch.randn(8, dtype=torch.float64)
        self.assertLessEqual(buf.quadratic_dissipation(init_v), 1e-12)
        buf.state = init_v.clone()
        e0 = float((buf.state * buf.state).sum().item())
        for _ in range(40):
            buf.step(dt=0.05)
        e1 = float((buf.state * buf.state).sum().item())
        self.assertLessEqual(e1, e0 + 1e-12)

    def test_07_torimind_live_module21_wiring_and_chartres_period12(self) -> None:
        self.assertEqual(len(CHARTRES_12_CYCLE), 12)
        node = 0
        visited = []
        for _ in range(12):
            node = chartres_next_shell(node)
            visited.append(node)
        self.assertEqual(len(set(visited)), 12)
        self.assertEqual(node, 0)

        tori = ToriMind(pool_capacity_motes=256, device="cpu")
        try:
            seen_shells = []
            for _ in range(12):
                rep = tori.step_awake_tick(aec_mic_pcm=None, camera_rgb=None, dt=0.025)
                self.assertGreaterEqual(rep.lee_yang_parity_gap, 0.0)
                self.assertGreaterEqual(rep.witness_norm_sq, 0.0)
                seen_shells.append(rep.chartres_shell_idx)
            self.assertEqual(len(set(seen_shells)), 12)
            self.assertEqual(seen_shells[-1], 0)
        finally:
            tori.close()


class TestUniversalZPDCurriculum(unittest.TestCase):
    def test_01_registry_counts_and_seed_spine_termination(self) -> None:
        self.assertEqual(len(TIER_A_CARTRIDGE_SCHEMAS), 21)
        self.assertEqual(len(TIER_B_MOUNT_SPECS), 5)
        spine = build_tier_a_seed_spine()
        sched = UniversalZPDCurriculumScheduler([spine])
        prev_rem = sched.remaining_count
        steps = 0
        while sched.remaining_count > 0:
            front = sched.frontier()
            self.assertGreater(len(front), 0)
            nxt = front[0]
            rem = sched.mark_mastered(nxt.node_id, verified=True)
            self.assertEqual(rem, prev_rem - 1)
            prev_rem = rem
            steps += 1
        self.assertEqual(steps, len(spine.nodes))
        self.assertEqual(sched.remaining_count, 0)

        # Diagnostic misconception triggers EpistemicQuestion abstention
        q = sched.probe_misconception("number_sense", "off_by_one_count", tick=12)
        self.assertIsNotNone(q)
        assert q is not None
        self.assertEqual(q.why_syndrome, "misconception_syndrome_detected")

    def test_02_tarjan_scc_rejects_cycles_and_self_loops(self) -> None:
        ranks = tarjan_scc_and_toposort(["a", "b", "c"], [("a", "b"), ("b", "c")])
        self.assertLess(ranks["a"], ranks["b"])
        self.assertLess(ranks["b"], ranks["c"])
        with self.assertRaises(ZPDCycleError):
            tarjan_scc_and_toposort(["a", "b"], [("a", "b"), ("b", "a")])
        with self.assertRaises(ZPDCycleError):
            tarjan_scc_and_toposort(["a"], [("a", "a")])

    def test_03_hard_ci_license_and_source_denylist(self) -> None:
        denied_cases = [
            ("clean_src", "CC-BY-NC-4.0", "", "A", False),
            ("clean_src", "GPL-3.0", "", "A", False),
            ("clean_src", "NOASSERTION", "", "A", False),
            ("clean_src", "NONE", "", "A", False),
            ("Junyi", "CC-BY-4.0", "", "A", False),
            ("ASSISTments", "MIT", "", "A", False),
            ("Khan-content", "CC-BY-4.0", "", "A", False),
            ("MOOCCubeX", "MIT", "", "A", False),
            ("wordbankr", "MIT", "pkg/wordbankr", "A", False),
            ("OpenSciEd K-5", "CC-BY-4.0", "", "A", False),
            ("OpenSciEd 9-12", "CC-BY-4.0", "", "A", False),
            ("withmarbleapp/os-taxonomy", "ODbL-1.0", "withmarbleapp/os-taxonomy/player/index.js", "B", False),
            ("commonsense/conceptnet5", "CC-BY-SA-4.0", "", "B", True),  # vendored forbidden!
        ]
        for src, lic, path_hint, tier, vendored in denied_cases:
            with self.subTest(src=src, lic=lic, vendored=vendored):
                with self.assertRaises(LicensePolicyViolationError):
                    validate_cartridge_license_and_source(
                        source_id=src,
                        spdx_license=lic,
                        path_hint=path_hint,
                        tier=tier,
                        vendored=vendored,
                    )

    def test_04_tier_b_sha256_pin_conceptnet_pruning_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            # Cyclic ConceptNet5 external mount -> pruned deterministically into DAG
            cn_path = tdir / "conceptnet_mount.json"
            cn_payload = {
                "nodes": [
                    {"node_id": "cat", "domain": "cs", "hard_prereqs": ["animal"], "confidence": 0.9},
                    {"node_id": "animal", "domain": "cs", "hard_prereqs": ["cat"], "confidence": 0.95},
                    {"node_id": "noisy_edge", "domain": "cs", "hard_prereqs": [], "confidence": 0.1},
                ]
            }
            cn_bytes = json.dumps(cn_payload).encode("utf-8")
            cn_path.write_bytes(cn_bytes)
            good_sha = hashlib.sha256(cn_bytes).hexdigest()

            m_b = load_tier_b_pinned_mount("commonsense/conceptnet5", cn_path, good_sha, min_confidence=0.5)
            self.assertNotIn("noisy_edge", m_b.nodes)
            self.assertEqual(len(m_b.nodes), 2)

            with self.assertRaises(ValueError):
                load_tier_b_pinned_mount("commonsense/conceptnet5", cn_path, "0" * 64)

            # Tier-A JSON manifest + CLI zpd-validate
            ta_path = tdir / "tier_a.json"
            ta_payload = {
                "manifest_id": "test_tier_a",
                "tier": "A",
                "spdx_license": "Apache-2.0",
                "nodes": [
                    {"node_id": "n0", "domain": "math", "source_id": "nng4", "spdx_license": "Apache-2.0"},
                    {"node_id": "n1", "domain": "math", "source_id": "nng4", "spdx_license": "Apache-2.0", "hard_prereqs": ["n0"]},
                ],
            }
            ta_path.write_text(json.dumps(ta_payload), encoding="utf-8")
            loaded = load_zpd_manifest_file(ta_path)
            self.assertEqual(len(loaded.nodes), 2)

            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "mote",
                    "zpd-validate",
                    "--zpd-manifest",
                    str(ta_path),
                    "--tier-b-mount",
                    f"commonsense/conceptnet5:{cn_path}:{good_sha}",
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("[mote zpd-validate] OK nodes=4", proc.stdout)

            # Verify --zpd-manifest / --tier-b-mount flags are accepted by `awake` parser
            help_proc = subprocess.run(
                [sys.executable, "-m", "mote", "awake", "--help"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(help_proc.returncode, 0)
            self.assertIn("--zpd-manifest", help_proc.stdout)
            self.assertIn("--tier-b-mount", help_proc.stdout)


class TestStage4RedTeamRegressions(unittest.TestCase):
    """Comprehensive regression suite covering every Stage 4 Gemini Carbon (High) finding."""

    def test_01_monotone_stage2_range_reduction_and_cuda_parity(self) -> None:
        from mote.column_engine import SparseMoteColumnPool

        test_phis = [1e-11, 1e-7, 0.0099, 0.0101, 0.5, 3.99, 4.01, 1e4]
        expected_lo = {1e-11, 1e-7, 0.0099, 0.0101}
        expected_hi = {3.99, 4.01, 1e4}

        pool_cpu = SparseMoteColumnPool(n_motes=len(test_phis), device="cpu")
        for i, ph in enumerate(test_phis):
            pool_cpu.psi_pool[i].zero_()
            pool_cpu.psi_pool[i, :, 0] = ph ** 0.5
        active = torch.arange(len(test_phis), dtype=torch.int32)
        res_cpu = pool_cpu.step_sparse(
            active,
            areal_ff=pool_cpu.control_plane.areal_cavities[0],
            areal_fb=pool_cpu.control_plane.areal_cavities[1],
            steps=1,
            dt=0.025,
            j_scale=0.0,
            d_base=0.5,
            use_cuda_kernel=False,
            clone_outputs=True,
        )
        for i, ph in enumerate(test_phis):
            out_phi = float(res_cpu.phi_mean[i].item())
            if ph in expected_lo:
                self.assertAlmostEqual(out_phi, 0.04, delta=1e-3, msg=f"pole flip/escape at phi_raw={ph}: got {out_phi}")
            elif ph in expected_hi:
                self.assertAlmostEqual(out_phi, 0.96, delta=1e-3, msg=f"drop/escape at phi_raw={ph}: got {out_phi}")
            else:
                self.assertAlmostEqual(out_phi, 0.5, delta=0.02)

        if torch.cuda.is_available():
            pool_gpu = SparseMoteColumnPool(n_motes=len(test_phis), device="cuda:0")
            for i, ph in enumerate(test_phis):
                pool_gpu.psi_pool[i].zero_()
                pool_gpu.psi_pool[i, :, 0] = ph ** 0.5
            res_gpu = pool_gpu.step_sparse(
                active.to("cuda:0"),
                areal_ff=pool_gpu.control_plane.areal_cavities[0],
                areal_fb=pool_gpu.control_plane.areal_cavities[1],
                steps=1,
                dt=0.025,
                j_scale=0.0,
                d_base=0.5,
                use_cuda_kernel=True,
                clone_outputs=True,
            )
            max_diff = float((res_gpu.phi_mean.cpu() - res_cpu.phi_mean).abs().max().item())
            self.assertLess(max_diff, 1e-6, msg=f"CUDA vs PyTorch parity drift {max_diff}")
            pool_gpu.control_plane.close()
        pool_cpu.control_plane.close()

    def test_02_2d_stationarity_and_corner_gaze_jacobian(self) -> None:
        from mote.cortical_plasticity import compute_signal_shift_stretch
        from mote.io_cradle import SCFoveatedCameraEyes

        s = torch.zeros((64, 4), dtype=torch.float32)
        s[:16] = 0.4
        s[16:32] = 0.2
        s[32:] = 0.05
        self.assertEqual(compute_signal_shift_stretch(s, s), (1.0, 0.0))
        self.assertEqual(compute_signal_shift_stretch(s, None), (1.0, 0.0))

        eyes = SCFoveatedCameraEyes(crop_px=64, embed_dim=128)
        yy = torch.linspace(0.0, 1.0, 64).unsqueeze(1).expand(64, 64)
        xx = torch.linspace(0.0, 1.0, 64).unsqueeze(0).expand(64, 64)
        rgb = torch.stack([xx, yy, xx * yy], dim=-1)
        for t in range(4):
            vis = eyes.observe(rgb)
            jac_norm = float(vis.gaze_jacobian_24x2.norm().item())
            self.assertGreater(jac_norm, 1e-3, msg=f"gaze_jacobian collapsed at tick {t}: {jac_norm}")

    def test_03_module21_math_hardening(self) -> None:
        eye16 = torch.eye(16, dtype=torch.float64)
        jc, _, ra, alphas = decompose_jspace_cone_triad(eye16[0], eye16, eye16[15])
        self.assertAlmostEqual(float(alphas[0].item()), 1.0, places=12)
        self.assertAlmostEqual(float(jc.norm().item()), 1.0, places=12)
        self.assertLess(float(ra.norm().item()), 1e-12)

        w = torch.randn(10, 6, dtype=torch.float64)
        x = torch.randn(6, dtype=torch.float64)
        c_vec = torch.full((6,), 4.2, dtype=torch.float64)
        p0 = dehaene_j_prime_project(w, x)
        p_w = dehaene_j_prime_project(w + torch.full((1, 6), 3.1, dtype=torch.float64), x)
        p_x = dehaene_j_prime_project(w, x + c_vec)
        self.assertTrue(torch.allclose(p0, p_w, atol=1e-12))
        self.assertTrue(torch.allclose(p0, p_x, atol=1e-12))
        xb = torch.randn(5, 6, dtype=torch.float64)
        self.assertEqual(tuple(dehaene_j_prime_project(w, xb).shape), (5, 10))

        sub3 = anisotropic_ising_kz_laminar_shunt(torch.randn(4, 4, 4), beta=0.15, k_z=1.0)
        sup2 = anisotropic_ising_kz_laminar_shunt(torch.randn(4, 4, 4), beta=0.50, k_z=0.0)
        self.assertEqual(sub3["regime"], "SUBCRITICAL_3D")
        self.assertEqual(sup2["regime"], "SUPERCRITICAL_2D_LAMINAR")

        # Differential zero-mean shear torque across filled core lanes 0..7 must still be zeroed!
        shear = torch.zeros((32, 3), dtype=torch.float32)
        shear[:4] = torch.tensor([2.0, 0.0, 0.0])
        shear[4:8] = torch.tensor([-2.0, 0.0, 0.0])
        shielded, info = unsold_warp32_core_torque_shield(torch.randn(32, 4), shear, filled_l_max=1)
        self.assertEqual(float(shielded[:8].abs().max().item()), 0.0)
        self.assertEqual(info["core_net_torque_norm"], 0.0)

        buf = ComovingNowSkewPadeBuffer(n_modes=8, gamma_exit=0.35)
        inj = torch.tensor([0.5, 0.0, 0.0, 0.0, 0.2, 0.5, 0.2, 0.3], dtype=torch.float64)
        for _ in range(200):
            buf.step(dt=0.025, inject=inj)
        self.assertLess(float((buf.state * buf.state).sum().item()), 100.0)

    def test_04_unified_slots_checkpoint_preverify_pager_dream_and_hr_causality(self) -> None:
        from mote.brain_checkpoint import BrainCheckpointManager
        from mote.dream_node import ShadowDreamVerifierNode
        from mote.phase1_cluster import Phase1ClusterConfig, RightHemisphereCompanionService, _CHORD_REQ, _CMD_SHUTDOWN, _CMD_STEP_CHORD, _CMD_HDR, _unpack_chord_response
        from mote.slab_pager import MultiTierSlabPager

        # 1. Unified pool/growth BF16 awake-slot ownership + 256x12b omega preservation
        tori = ToriMind(pool_capacity_motes=300, device="cpu")
        try:
            # Customize per-spinor omega on a non-neonatal column 260
            tori.growth.records[260] = tori.growth.records[0].__class__(
                col_id=260, generation=1, age_ticks=100, last_routed_tick=1, is_awake=True, is_neonatal_core=False
            )
            slot260 = tori.pool.acquire_awake_slot(260, overlay=tori.overlay)
            custom_om = torch.linspace(0.6, 1.4, 256, dtype=torch.float32)
            tori.pool.omega_pool[260].copy_(custom_om)
            hib = tori.growth.hibernate_lru_warm_motes(
                tori.pool.psi_pool,
                tori.pool.nf4_taps_u32,
                tori.pool.scales_fp16,
                tori.pool.w_out_scale_fp16,
                tori.pool.omega_pool,
                tori.pool.col_area_ids,
                tori.pool.col_archetypes,
                count=1,
                col_awake_slots=tori.pool.col_awake_slots,
                overlay=tori.overlay,
                router=tori.router,
                pool=tori.pool,
                col_ahp_mask=tori.pool.col_ahp_mask,
            )
            self.assertEqual(hib, 1)
            self.assertEqual(tori.pool._awake_slot_owner[slot260], -1)
            tori.pool.omega_pool[260].fill_(1.0)
            woke = tori.growth.wake_mote(
                260,
                psi_pool=tori.pool.psi_pool,
                nf4_taps_u32=tori.pool.nf4_taps_u32,
                scales_fp16=tori.pool.scales_fp16,
                w_out_scale_fp16=tori.pool.w_out_scale_fp16,
                omega_pool=tori.pool.omega_pool,
                col_area_ids=tori.pool.col_area_ids,
                col_archetypes=tori.pool.col_archetypes,
                router=tori.router,
                pool=tori.pool,
                overlay=tori.overlay,
                col_ahp_mask=tori.pool.col_ahp_mask,
            )
            self.assertTrue(woke)
            self.assertLess(float((tori.pool.omega_pool[260] - custom_om).abs().max().item()), 1e-2)

            # 2. Dream NREM warp_dirty preserves zero-delta warps bit-identically
            slot0 = int(tori.pool.col_awake_slots[0].item())
            tori.overlay.delta_w_bf16.zero_()
            tori.overlay.delta_w_bf16[slot0, 128:160, :] = 0.08  # Warp 4 only
            w0_before = tori.pool.nf4_taps_u32[0, :32].clone()
            s0_before = tori.pool.scales_fp16[0, 0].clone()
            dream = ShadowDreamVerifierNode(downscale_factor=1.0)
            dream.run_sleep_cycle(tori, replay_episodes=[], blind_probes=[])
            self.assertTrue(torch.equal(tori.pool.nf4_taps_u32[0, :32], w0_before))
            self.assertTrue(torch.equal(tori.pool.scales_fp16[0, 0], s0_before))

            # 3. Checkpoint saves growth._next_col_id, rebuilds awake slot table & pre-verifies SHA-256
            with tempfile.TemporaryDirectory() as td:
                cm = BrainCheckpointManager(td)
                tori.growth._next_col_id = 277
                tori.growth.tick = 42
                sb = cm.save_checkpoint(tori)
                tori.growth._next_col_id = 10
                tori.pool._awake_slot_owner = [-1] * tori.pool.max_awake
                cm.load_latest_checkpoint(tori)
                self.assertEqual(tori.growth._next_col_id, 277)
                self.assertEqual(tori.growth.tick, 42)
                self.assertEqual(tori.pool._awake_slot_owner[int(tori.pool.col_awake_slots[0].item())], 0)

                # Tamper shard 0 -> live tori.tick MUST stay unmutated!
                tori.tick = 999
                s0_path = cm.shards_dir / sb["shard_files"]["0"]
                raw0 = bytearray(s0_path.read_bytes())
                raw0[-1] ^= 0xFF
                s0_path.write_bytes(bytes(raw0))
                with self.assertRaises(RuntimeError):
                    cm.load_latest_checkpoint(tori)
                self.assertEqual(tori.tick, 999)

            # 4. attach_slab_pager reserves neonatal slots and translates virtual gid >= pool.n_motes
            pager = MultiTierSlabPager(tori.pool, max_virtual_motes=400, warm_ram_capacity_motes=128)
            tori.attach_slab_pager(pager)
            self.assertEqual(int(pager.vram_owner[0].item()), 0)
            self.assertNotIn(0, pager._free_vram_stack)
            pager.allocate_virtual_motes(40, area_offset=300) if "area_offset" in pager.allocate_virtual_motes.__code__.co_varnames else pager.allocate_virtual_motes(40)
            # Ensure a virtual gid >= pool.n_motes exists in warm RAM and routes cleanly
            gid_hi = max(300, pager.allocated_virtual_motes - 1)
            if gid_hi >= pager.allocated_virtual_motes:
                pager.allocate_virtual_motes(gid_hi - pager.allocated_virtual_motes + 1)
            tori.router.register_column(gid_hi, torch.randn(126), subsystem="open_association_dmn", vram_resident=False)
            loaded_slots, _ = pager.prefetch_to_vram([gid_hi], current_tick=tori.tick + 1, overlay=tori.overlay, router=tori.router)
            self.assertEqual(len(loaded_slots), 1)
            self.assertIn(gid_hi, tori.router._vram_resident)
            rep = tori.step_awake_tick(aec_mic_pcm=None, camera_rgb=None, dt=0.025)
            self.assertGreater(rep.active_motes, 0)
        finally:
            tori.close()

        # 5. RightHemisphereCompanionService responds causally to distinct incoming H_L chords on area 43
        def _probe_hr(chord_vals: list[float]) -> torch.Tensor:
            from mote.fabric import DualSocketWhiteMatterFabric

            svc = RightHemisphereCompanionService(Phase1ClusterConfig.for_loopback_test(), pool_capacity_motes=64, device="cpu")
            p0, p1 = svc.start_background()
            try:
                cli = DualSocketWhiteMatterFabric(host="127.0.0.1", ch1_host="127.0.0.1")
                cli.connect_pair(p0, p1, timeout=2.0)
                try:
                    # Two ticks so H_R steps with chord injected on Claustrum (43) and feeds back out
                    cli.send_wave_ch0(_CHORD_REQ.pack(_CMD_STEP_CHORD, 1, *chord_vals))
                    cli.recv_wave_ch0()
                    cli.send_wave_ch0(_CHORD_REQ.pack(_CMD_STEP_CHORD, 2, *chord_vals))
                    hr_out, _ = _unpack_chord_response(cli.recv_wave_ch0())
                    cli.send_wave_ch0(_CMD_HDR.pack(_CMD_SHUTDOWN))
                    cli.recv_wave_ch0()
                    return hr_out.clone()
                finally:
                    cli.close()
            finally:
                svc.stop()

        c_a = [1.0, 0.0, 0.0, 0.0] * 4
        c_b = [0.0, 1.0, 0.0, 0.0] * 4
        hr_a = _probe_hr(c_a)
        hr_b = _probe_hr(c_b)
        self.assertGreater(float((hr_a - hr_b).norm().item()), 1e-4, msg="H_R did not respond causally to area 43!")

    def test_05_zpd_security_hardening(self) -> None:
        # Relative player/, non-data/schema os-taxonomy, punctuation variants
        denied = [
            ("withmarbleapp/os-taxonomy", "ODbL-1.0", "player/index.js", "B", False),
            ("withmarbleapp/os-taxonomy", "ODbL-1.0", "player", "B", False),
            ("withmarbleapp/os-taxonomy", "ODbL-1.0", "src/app.json", "B", False),
            ("usaco.guide", "MIT", "", "A", False),
            ("Khan Content", "CC-BY-4.0", "", "A", False),
            ("openscied/k-5", "CC-BY-4.0", "", "A", False),
            ("openscied-9-12", "CC-BY-4.0", "", "A", False),
        ]
        for src, lic, ph, tier, vend in denied:
            with self.subTest(src=src, path=ph):
                with self.assertRaises(LicensePolicyViolationError):
                    validate_cartridge_license_and_source(
                        source_id=src, spdx_license=lic, path_hint=ph, tier=tier, vendored=vend
                    )

        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            data_dir = tdir / "data"
            player_dir = tdir / "player"
            data_dir.mkdir()
            player_dir.mkdir()

            # Valid external os-taxonomy data/ mount succeeds
            good_path = data_dir / "mount.json"
            good_bytes = json.dumps({"nodes": [{"node_id": "t0", "domain": "math", "hard_prereqs": []}]}).encode("utf-8")
            good_path.write_bytes(good_bytes)
            good_sha = hashlib.sha256(good_bytes).hexdigest()
            m_ok = load_tier_b_pinned_mount("withmarbleapp/os-taxonomy", good_path, good_sha)
            self.assertEqual(len(m_ok.nodes), 1)

            # Symlink pointing into player/ is rejected!
            bad_target = player_dir / "index.json"
            bad_target.write_bytes(good_bytes)
            sym_path = data_dir / "evil_link.json"
            sym_path.symlink_to(bad_target)
            with self.assertRaises(LicensePolicyViolationError):
                load_tier_b_pinned_mount("withmarbleapp/os-taxonomy", sym_path, good_sha)

            # Laundered CC-BY-NC-4.0 / Junyi sub-node inside Tier-B mount is rejected!
            launder_path = data_dir / "launder.json"
            launder_bytes = json.dumps({
                "nodes": [{"node_id": "x0", "domain": "math", "source_id": "Junyi", "spdx_license": "CC-BY-NC-4.0"}]
            }).encode("utf-8")
            launder_path.write_bytes(launder_bytes)
            with self.assertRaises(LicensePolicyViolationError):
                load_tier_b_pinned_mount(
                    "withmarbleapp/os-taxonomy", launder_path, hashlib.sha256(launder_bytes).hexdigest()
                )

            # Repo-internal Tier-B file is rejected as vendored!
            repo_probe = REPO_ROOT / ".tmp_tier_b_probe_delete_me.json"
            try:
                repo_probe.write_bytes(good_bytes)
                with self.assertRaises(LicensePolicyViolationError):
                    load_tier_b_pinned_mount("commonsense/conceptnet5", repo_probe, good_sha)
            finally:
                repo_probe.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
