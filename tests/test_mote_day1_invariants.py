# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""v0.2.0 invariant tests for Mote & Tori (12 Lean theorems, GA102 L2 silicon, 8-warp, 12-DOF vocal)."""

from __future__ import annotations

import ctypes
import getpass
import hashlib
import json
import re
import shutil
import subprocess
import unittest
from pathlib import Path

import torch

from mote import (
    BRAIN_SUBSYSTEM_ARCHITECTURE,
    CANONICAL_VOCAL_TRACT_12DOF,
    DEFAULT_L2_BUDGET_BYTES,
    GA102_L2_WAY_BYTES,
    GA102_PINNED_TIER0_WAYS,
    HUMAN_WHOLE_BRAIN_NEURONS,
    LAMINAR_8WARP_LAYOUT,
    MICROCIRCUIT_ARCHETYPES,
    MOTE_ACTIVE_BYTES,
    MOTE_QUIESCENT_BYTES,
    PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS,
    PHASE1_TARGET_BRAIN_NEURONS,
    C6320pSledSpec,
    ClusterTopology,
    DualChannelLanQoSSpec,
    MoteColumnSpec,
    Phase1LiveHardwareScan,
    Tier0L2ControlPlaneSpec,
    ToriSeedConfig,
    VocalTractPlantSpec,
    compute_learning_progress_curiosity,
    symmetric_bud_mote_state,
    turrigiano_scale_step,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestMoteFoundationInvariants(unittest.TestCase):
    def test_01_lean_spec_lock_and_zero_sorry(self) -> None:
        lock_path = REPO_ROOT / "lean" / "MoteInvariants" / "SPEC_LOCK.json"
        self.assertTrue(lock_path.is_file(), f"Missing {lock_path}")
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(lock["package"], "MoteInvariants")
        self.assertEqual(lock["lean_version"], "4.14.0")
        self.assertFalse(lock["mathlib"])
        self.assertEqual(len(lock["files"]), 9)

        lake_bin = shutil.which("lake")
        if lake_bin is None:
            cand = Path.home() / ".elan" / "bin" / "lake"
            lake_bin = str(cand) if cand.exists() else None
        if lake_bin is not None:
            proc = subprocess.run(
                [lake_bin, "build"],
                cwd=str(REPO_ROOT / "lean" / "MoteInvariants"),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"lake build failed:\n{proc.stdout}\n{proc.stderr}")

        total_theorems = 0
        for filename, expected_hash in lock["files"].items():
            lean_file = REPO_ROOT / "lean" / "MoteInvariants" / filename
            self.assertTrue(lean_file.is_file(), f"Missing {lean_file}")
            raw = lean_file.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            self.assertEqual(digest, expected_hash, f"SHA-256 mismatch on {filename}")

            text = raw.decode("utf-8")
            # Nested Lean /- ... -/ comment stripper + -- line comment stripper
            out_chars: list[str] = []
            i = 0
            n = len(text)
            depth = 0
            while i < n:
                if depth == 0 and text[i : i + 2] == "--":
                    j = text.find("\n", i + 2)
                    i = n if j < 0 else j
                    continue
                if text[i : i + 2] == "/-":
                    depth += 1
                    i += 2
                    continue
                if depth > 0 and text[i : i + 2] == "-/":
                    depth -= 1
                    i += 2
                    continue
                if depth == 0:
                    out_chars.append(text[i])
                i += 1
            code_only = "".join(out_chars)
            for banned in (
                r"\bsorry\b",
                r"\badmit\b",
                r"\baxiom\b",
                r"\bunsafe\b",
                r"\bextern\b",
                r"\bimplemented_by\b",
                r"\bnative_decide\b",
                r"\bbv_decide\b",
                r"\bset_option\b",
                r"\bpartial\b",
            ):
                self.assertNotRegex(code_only, banned)
            for thm in lock["theorems"][filename]:
                self.assertIn(f"theorem {thm}", text)
                total_theorems += 1
        self.assertEqual(total_theorems, 72)

    def test_02_c6320p_dual_imc_and_flat_mcdram_rules(self) -> None:
        for invalid in (0, 3, 5, 7):
            with self.assertRaises(ValueError):
                C6320pSledSpec(chassis_id=0, sled_id=0, role="test", dimm_count=invalid)
        for bad_mode in ("hybrid", "cache"):
            with self.assertRaises(ValueError):
                C6320pSledSpec(
                    chassis_id=0, sled_id=0, role="test", dimm_count=2, mcdram_mode=bad_mode
                )

        self.assertEqual(C6320pSledSpec(0, 0, "min", 1).populated_slots, ("A1",))
        self.assertEqual(C6320pSledSpec(0, 1, "lobe", 2).populated_slots, ("A1", "D1"))
        self.assertEqual(C6320pSledSpec(0, 2, "hub", 4).populated_slots, ("A1", "B1", "D1", "E1"))
        self.assertEqual(
            C6320pSledSpec(0, 3, "full", 6).populated_slots,
            ("A1", "B1", "C1", "D1", "E1", "F1"),
        )

    def test_03_cluster_inventory_phase1_phase2_and_dwell(self) -> None:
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
        self.assertEqual(p1.lan_qos.min_thalamic_dwell_ticks, 10)
        self.assertGreaterEqual(p1.lan_qos.max_burst_bytes_per_dwell(), 80 * (1024 ** 2))

        q_dual = DualChannelLanQoSSpec.for_phase1_dual_1gbps(direct_link_active=True)
        q_single = DualChannelLanQoSSpec.for_phase1_dual_1gbps(direct_link_active=False)
        self.assertTrue(q_dual.check_headroom())
        self.assertTrue(q_single.check_headroom())
        self.assertEqual(q_dual.link_gbps, 2.0)
        self.assertEqual(q_single.link_gbps, 1.0)
        self.assertEqual(q_dual.max_burst_bytes_per_dwell(), 22_500_000)

        scan = Phase1LiveHardwareScan()
        self.assertAlmostEqual(scan.total_os_ram_gib, 119.38, places=2)
        self.assertAlmostEqual(scan.total_physical_vram_gib, 47.58, places=2)
        self.assertEqual(scan.total_nvme_tb, 4.0)
        self.assertAlmostEqual(scan.total_nvme_formatted_gib, 3726.0, places=1)
        self.assertGreater(scan.max_nvme_rich_neurons_32b, 110_000_000_000)
        self.assertGreater(scan.max_nvme_quiescent_neurons_10b, 350_000_000_000)
        self.assertTrue(scan.node1_has_avx512)
        self.assertFalse(scan.node2_has_avx512)
        self.assertEqual(scan.usable_hot_vram_bytes(24 * 1024 * 1024 * 1024), 23 * 1024 * 1024 * 1024)
        self.assertEqual(scan.usable_hot_vram_bytes(512 * 1024 * 1024), 0)

        c30 = ClusterTopology.for_c6320p_dimm_inventory(30)
        self.assertEqual(c30.total_live_memory_gib, 1346)
        self.assertEqual(c30.total_knl_cores, 768)
        self.assertEqual(ClusterTopology.for_c6320p_dimm_inventory(36).total_live_memory_gib, 1538)
        self.assertEqual(ClusterTopology.for_c6320p_dimm_inventory(48).total_live_memory_gib, 1922)

        c72 = ClusterTopology.for_c6320p_dimm_inventory(72)
        self.assertEqual(c72.total_live_memory_gib, 2690)
        self.assertGreater(c72.estimate_nf4_neurons(32, runtime_headroom_fraction=0.0), HUMAN_WHOLE_BRAIN_NEURONS)
        self.assertGreater(c72.estimate_quiescent_nf4_neurons(10), 270_000_000_000)

    def test_04_ga102_l2_silicon_and_tier0_control_plane(self) -> None:
        cp = Tier0L2ControlPlaneSpec()
        self.assertEqual(cp.total_bytes, 837_632)
        self.assertEqual(cp.pkm_addressable_motes, 1_073_741_824)
        self.assertEqual(cp.trn_quota_sum, 256)
        self.assertTrue(cp.is_valid())
        self.assertLessEqual(cp.total_bytes, GA102_PINNED_TIER0_WAYS * GA102_L2_WAY_BYTES)

        if torch.cuda.is_available():
            cudart = ctypes.CDLL("libcudart.so")
            val = ctypes.c_int()
            rc = cudart.cudaDeviceGetAttribute(ctypes.byref(val), 108, 0)
            self.assertEqual(rc, 0)
            self.assertGreaterEqual(val.value, DEFAULT_L2_BUDGET_BYTES)

    def test_05_eight_warp_laminar_budding_and_turrigiano(self) -> None:
        spec = MoteColumnSpec()
        self.assertTrue(spec.fits_l2_budget())
        self.assertEqual(spec.mote_hot_bytes, MOTE_ACTIVE_BYTES)
        self.assertEqual(spec.mote_quiescent_bytes, MOTE_QUIESCENT_BYTES)
        self.assertLessEqual(spec.total_active_l2_bytes, DEFAULT_L2_BUDGET_BYTES)
        self.assertEqual(len(MICROCIRCUIT_ARCHETYPES), 4)

        exc = sum(hi - lo for _, lo, hi, kind in LAMINAR_8WARP_LAYOUT if kind == "excitatory")
        inh = sum(hi - lo for _, lo, hi, kind in LAMINAR_8WARP_LAYOUT if kind == "inhibitory")
        self.assertEqual((exc, inh, exc + inh), (192, 64, 256))

        # Test exact fp16-scale NF4 zero-shock split + 18-generation band-clamped omega detuning
        gen = torch.Generator().manual_seed(42)
        psi = torch.randn(256, 4, generator=gen)
        psi = psi * (0.7 / psi.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        w_nibble = torch.randn(64, 256, generator=gen)
        scale_fp16 = torch.full((64, 1), 0.5, dtype=torch.float16)
        omega = torch.ones((256,))

        pa, pb, wa, wb, oa, ob, sa, sb = symmetric_bud_mote_state(
            psi, w_nibble, omega, freq_break=0.035, generation=0, scale_out_fp16=scale_fp16
        )
        parent_out = (w_nibble * scale_fp16.float()) @ psi
        bud_out = ((wa * sa.float()) @ pa) + ((wb * sb.float()) @ pb)
        self.assertLess((bud_out - parent_out).abs().max().item(), 1e-6)

        # Simulate 18 consecutive generations along upper branch: stays strictly clamped inside [0.5, 2.0]
        om_hi = omega.clone()
        for g in range(18):
            _, _, _, _, _, om_hi, _, _ = symmetric_bud_mote_state(
                psi, w_nibble, om_hi, freq_break=0.035, generation=g, omega_bounds=(0.5, 2.0)
            )
        self.assertLessEqual(float(om_hi.max().item()), 2.0)
        self.assertGreaterEqual(float(om_hi.min().item()), 0.5)

        # Turrigiano multiplicative recovery restores silent specialized daughter scale upward
        tiny_scale = torch.full((8,), 2.0 ** -10, dtype=torch.float16)
        low_phi = torch.full((8,), 0.05)
        recovered = turrigiano_scale_step(tiny_scale, low_phi, phi_target=0.35, kappa=0.5)
        self.assertTrue(bool((recovered.float() > tiny_scale.float()).all().item()))

    def test_06_learning_progress_curiosity_and_12dof_vocal_tract(self) -> None:
        # Stationary noise (eSlow == eFast) and dark room (0, 0) yield identically 0 curiosity
        self.assertEqual(
            float(compute_learning_progress_curiosity(torch.tensor(0.42), torch.tensor(0.42)).item()),
            0.0,
        )
        self.assertEqual(
            float(compute_learning_progress_curiosity(torch.tensor(0.0), torch.tensor(0.0)).item()),
            0.0,
        )
        self.assertGreater(
            float(compute_learning_progress_curiosity(torch.tensor(0.50), torch.tensor(0.32)).item()),
            0.0,
        )

        cfg = ToriSeedConfig()
        self.assertEqual(cfg.neonatal_neuron_count, 65_536)
        self.assertEqual(cfg.phase1_growth_ceiling_neurons, PHASE1_TARGET_BRAIN_NEURONS)
        self.assertEqual(cfg.motor_seed_ceiling_neurons, PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS)
        self.assertEqual(len(cfg.subsystems), 8)
        self.assertIn("sensorimotor_spinocerebellar_seed", BRAIN_SUBSYSTEM_ARCHITECTURE)
        self.assertEqual(cfg.cradle.vocal_plant.dof, 12)
        self.assertEqual(len(CANONICAL_VOCAL_TRACT_12DOF), 12)
        self.assertEqual(cfg.cradle.vocal_plant.active_backend, "waveguide_1d_v1")
        self.assertAlmostEqual(cfg.cradle.vocal_plant.virtual_sidetone_delay_ms, 22.0)
        self.assertTrue(cfg.cradle.microphone_ears)
        self.assertTrue(cfg.cradle.speaker_voice_with_corollary_discharge)
        self.assertTrue(cfg.cradle.camera_foveated_vision)
        self.assertTrue(cfg.cradle.virtual_motor_efference_bus)
        with self.assertRaises(ValueError):
            VocalTractPlantSpec(active_backend="unknown_backend")

        # Bond-strengthened multi-year face/voice EntityID persistence (days -> months -> decades)
        em = cfg.entity_memory
        self.assertEqual(em.half_life_scale_days(0.0), 7.0)
        self.assertGreater(em.half_life_scale_days(2.0), 365.0)
        self.assertGreater(em.half_life_scale_days(10.0), 9_000.0)
        self.assertLess(em.retention_strength(365.0, bond_score=0.0), 0.30)
        self.assertGreater(em.retention_strength(365.0, bond_score=10.0), 0.98)
        self.assertEqual(em.pnn_crystallization_bond_threshold, 5.0)

    def test_07_repository_hygiene_and_headers(self) -> None:
        forbidden = [
            "/" + "home" + "/",
            "\\" + "operatorname",
            getpass.getuser(),
        ]
        checked = 0
        for path in REPO_ROOT.rglob("*"):
            if any(part in {".git", ".lake", "__pycache__", ".mote_state"} for part in path.parts):
                continue
            if not path.is_file() or path.suffix not in {".py", ".lean", ".md", ".cu"}:
                continue
            text = path.read_text(encoding="utf-8")
            for pat in forbidden:
                self.assertNotIn(pat, text, f"Forbidden token {pat!r} found in {path}")
            if path.suffix in {".py", ".lean", ".cu"}:
                self.assertIn("Copyright 2026 Michael Rainwater", text, f"Missing header in {path}")
                self.assertIn("Apache License, Version 2.0", text, f"Missing license in {path}")
            checked += 1
        self.assertGreaterEqual(checked, 8)
        for doc_name in ("README.md", "NOTICE", "ARCHITECTURE_MASTER_PLAN.md"):
            doc_txt = (REPO_ROOT / doc_name).read_text(encoding="utf-8")
            self.assertIn("@cirnosad", doc_txt, f"Missing @cirnosad attribution in {doc_name}")
            self.assertIn("@MpoukasNikos", doc_txt, f"Missing @MpoukasNikos attribution in {doc_name}")


if __name__ == "__main__":
    unittest.main()
