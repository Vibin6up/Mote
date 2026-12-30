# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Day-1 invariant tests for Mote (v0.1.0) & Tori hardware/column/Lean lock."""

from __future__ import annotations

import getpass
import hashlib
import json
import re
import unittest
from pathlib import Path

import torch

from mote import (
    BRAIN_SUBSYSTEM_ARCHITECTURE,
    HUMAN_WHOLE_BRAIN_NEURONS,
    PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS,
    PHASE1_TARGET_BRAIN_NEURONS,
    C6320pSledSpec,
    ClusterTopology,
    MoteColumnSpec,
    ToriSeedConfig,
    symmetric_bud_mote_state,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestMoteDay1Invariants(unittest.TestCase):
    def test_01_lean_spec_lock_and_zero_sorry(self) -> None:
        lock_path = REPO_ROOT / "lean" / "MoteInvariants" / "SPEC_LOCK.json"
        self.assertTrue(lock_path.is_file(), f"Missing {lock_path}")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(lock["package"], "MoteInvariants")
        self.assertEqual(lock["lean_version"], "4.14.0")
        self.assertFalse(lock["mathlib"])
        self.assertEqual(len(lock["files"]), 1)

        total_theorems = 0
        for filename, expected_hash in lock["files"].items():
            lean_file = REPO_ROOT / "lean" / "MoteInvariants" / filename
            self.assertTrue(lean_file.is_file(), f"Missing {lean_file}")
            raw = lean_file.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            self.assertEqual(digest, expected_hash, f"SHA-256 mismatch on {filename}")

            text = raw.decode("utf-8")
            code_only = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
            code_only = re.sub(r"--.*$", "", code_only, flags=re.MULTILINE)
            self.assertNotRegex(code_only, r"\bsorry\b")
            self.assertNotRegex(code_only, r"\badmit\b")
            self.assertNotRegex(code_only, r"\baxiom\b")
            for thm in lock["theorems"][filename]:
                self.assertIn(f"theorem {thm}", text)
                total_theorems += 1
        self.assertEqual(total_theorems, 8)

    def test_02_c6320p_dual_imc_rules(self) -> None:
        for invalid in (0, 3, 5, 7):
            with self.assertRaises(ValueError):
                C6320pSledSpec(chassis_id=0, sled_id=0, role="test", dimm_count=invalid)

        self.assertEqual(C6320pSledSpec(0, 0, "min", 1).populated_slots, ("A1",))
        self.assertEqual(C6320pSledSpec(0, 1, "lobe", 2).populated_slots, ("A1", "D1"))
        self.assertEqual(C6320pSledSpec(0, 2, "hub", 4).populated_slots, ("A1", "B1", "D1", "E1"))
        self.assertEqual(
            C6320pSledSpec(0, 3, "full", 6).populated_slots,
            ("A1", "B1", "C1", "D1", "E1", "F1"),
        )

    def test_03_cluster_inventory_phase1_and_phase2_ladder(self) -> None:
        p1 = ClusterTopology.for_phase1_two_pc()
        s1 = p1.summary()
        self.assertEqual(s1["hardware_phase"], 1)
        self.assertEqual(s1["knl_sleds"], 0)
        self.assertEqual(s1["vram_gib"], 48)
        self.assertEqual(s1["mcdram_gib"], 0)
        self.assertEqual(s1["total_ddr_gib"], 122)
        self.assertEqual(s1["total_live_memory_gib"], 170)
        self.assertGreaterEqual(s1["total_nvme_tb"], 4)
        self.assertGreater(s1["estimated_nf4_neurons_32b"], 5_000_000_000)
        self.assertGreaterEqual(s1["estimated_nf4_neurons_10b_quiescent"], PHASE1_TARGET_BRAIN_NEURONS)
        fit1 = p1.fits_phase1_target_brain(PHASE1_TARGET_BRAIN_NEURONS)
        self.assertTrue(fit1["quiescent_10b_fits_live_ram_vram"])
        self.assertTrue(fit1["rich_32b_fits_live_plus_nvme"])
        self.assertTrue(p1.lan_qos.check_headroom())

        c30 = ClusterTopology.for_c6320p_dimm_inventory(30)
        s30 = c30.summary()
        self.assertEqual(s30["hardware_phase"], 2)
        self.assertEqual(s30["knl_sleds"], 12)
        self.assertEqual(s30["total_dimms"], 30)
        self.assertEqual(s30["total_knl_cores"], 768)
        self.assertEqual(s30["total_knl_threads"], 3072)
        self.assertEqual(s30["vram_gib"], 72)
        self.assertEqual(s30["mcdram_gib"], 192)
        self.assertEqual(s30["fast_tier_gib"], 264)
        self.assertEqual(s30["knl_ddr4_gib"], 960)
        self.assertEqual(s30["total_ddr_gib"], 1082)
        self.assertEqual(s30["total_live_memory_gib"], 1346)
        self.assertGreater(s30["estimated_nf4_neurons_32b"], 40_000_000_000)
        self.assertTrue(c30.lan_qos.check_headroom())

        c36 = ClusterTopology.for_c6320p_dimm_inventory(36)
        self.assertEqual(c36.total_live_memory_gib, 1538)

        c48 = ClusterTopology.for_c6320p_dimm_inventory(48)
        self.assertEqual(c48.total_live_memory_gib, 1922)

        c72 = ClusterTopology.for_c6320p_dimm_inventory(72)
        self.assertEqual(c72.total_live_memory_gib, 2690)
        self.assertGreater(c72.estimate_nf4_neurons(32, runtime_headroom_fraction=0.0), HUMAN_WHOLE_BRAIN_NEURONS)
        self.assertGreater(c72.estimate_nf4_neurons(32), 84_000_000_000)
        self.assertGreater(c72.estimate_quiescent_nf4_neurons(10), 270_000_000_000)

    def test_04_mote_column_l2_bound_and_zero_shock_budding(self) -> None:
        spec = MoteColumnSpec()
        self.assertTrue(spec.fits_l2_budget())
        self.assertLessEqual(spec.total_active_l2_bytes, 4_456_448)
        self.assertGreaterEqual(spec.min_quadrature_throat, 0.0384 - 1e-9)

        cfg = ToriSeedConfig()
        self.assertEqual(cfg.neonatal_neuron_count, 65_536)
        self.assertEqual(cfg.phase1_growth_ceiling_neurons, PHASE1_TARGET_BRAIN_NEURONS)
        self.assertEqual(cfg.motor_seed_ceiling_neurons, PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS)
        self.assertEqual(len(cfg.subsystems), 8)
        self.assertIn("sensorimotor_spinocerebellar_seed", BRAIN_SUBSYSTEM_ARCHITECTURE)
        self.assertTrue(cfg.cradle.microphone_ears)
        self.assertTrue(cfg.cradle.speaker_voice_with_corollary_discharge)
        self.assertTrue(cfg.cradle.camera_foveated_vision)
        self.assertTrue(cfg.cradle.virtual_motor_efference_bus)
        self.assertAlmostEqual(cfg.d_left, 5.0 / 64.0)
        self.assertAlmostEqual(cfg.d_right, 0.0)

        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda:0"))

        gen = torch.Generator().manual_seed(42)
        psi_cpu = torch.randn(256, 4, generator=gen)
        psi_cpu = psi_cpu * (0.7 / psi_cpu.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        w_cpu = torch.randn(64, 256, generator=gen)
        omega_cpu = torch.full((256,), 1.0)

        for dev in devices:
            psi = psi_cpu.to(dev)
            w = w_cpu.to(dev)
            omega = omega_cpu.to(dev)
            parent_out = w @ psi
            pa, pb, wa, wb, oa, ob = symmetric_bud_mote_state(psi, w, omega, freq_break=0.035)
            bud_out = (wa @ pa) + (wb @ pb)
            shock = (bud_out - parent_out).abs().max().item()
            self.assertLess(shock, 1e-6)
            self.assertAlmostEqual(float(oa[0].item()), 0.965, places=5)
            self.assertAlmostEqual(float(ob[0].item()), 1.035, places=5)

    def test_05_repository_hygiene_and_headers(self) -> None:
        forbidden = [
            "/" + "home" + "/",
            "\\" + "operatorname",
            getpass.getuser(),
        ]
        checked = 0
        for path in REPO_ROOT.rglob("*"):
            if any(part in {".git", ".lake", "__pycache__", ".mote_state"} for part in path.parts):
                continue
            if not path.is_file() or path.suffix not in {".py", ".lean", ".md"}:
                continue
            text = path.read_text(encoding="utf-8")
            for pat in forbidden:
                self.assertNotIn(pat, text, f"Forbidden token {pat!r} found in {path}")
            if path.suffix in {".py", ".lean"}:
                self.assertIn("Copyright 2026 Michael Rainwater", text, f"Missing header in {path}")
                self.assertIn("Apache License, Version 2.0", text, f"Missing license in {path}")
            checked += 1
        self.assertGreaterEqual(checked, 8)


if __name__ == "__main__":
    unittest.main()
