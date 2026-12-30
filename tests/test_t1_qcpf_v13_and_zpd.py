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
        self.assertEqual(len(lock["files"]), 3)
        total_thms = sum(len(v) for v in lock["theorems"].values())
        self.assertEqual(total_thms, 30)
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


if __name__ == "__main__":
    unittest.main()
