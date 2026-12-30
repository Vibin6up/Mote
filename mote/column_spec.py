# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Mote 256-spinor microcolumn tile spec, Tori seed config & zero-shock symmetric budding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch

DEFAULT_L2_BUDGET_BYTES: int = 4_456_448  # 4.25 MiB per GPU

# Reference human neuron counts (Herculano-Houzel & Azevedo, J. Comp. Neurol. 2009)
HUMAN_CEREBRAL_CORTEX_NEURONS: int = 16_340_000_000
HUMAN_SUPPORTING_SUBCORTEX_NEURONS: int = 690_000_000
PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS: int = 50_000_000
PHASE1_TARGET_BRAIN_NEURONS: int = (
    HUMAN_CEREBRAL_CORTEX_NEURONS
    + HUMAN_SUPPORTING_SUBCORTEX_NEURONS
    + PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS
)  # 17,080,000,000
HUMAN_WHOLE_BRAIN_NEURONS: int = 86_060_000_000

# All 8 wired brain subsystems present from Day 1 (motor seed starts compact and buds in Phase 2)
BRAIN_SUBSYSTEM_ARCHITECTURE: Tuple[str, ...] = (
    "bilateral_cerebral_cortex",
    "thalamus_trn_router",
    "hippocampus_entorhinal_holon",
    "basal_ganglia_opal_stn",
    "superior_colliculus_foveal_gaze",
    "limbic_neuromod_astrocyte_homeostat",
    "cognitive_vocal_neocerebellum_crus1_2",
    "sensorimotor_spinocerebellar_seed",
)


@dataclass(frozen=True)
class SensoryVocalCradleSpec:
    """Live Phase-1 communication and learning organs attached to Tori."""

    microphone_ears: bool = True
    speaker_voice_with_corollary_discharge: bool = True
    camera_foveated_vision: bool = True
    virtual_motor_efference_bus: bool = True
    audio_sample_rate_hz: int = 24_000
    camera_fovea_crop_px: int = 256


@dataclass(frozen=True)
class MoteColumnSpec:
    """Anatomy of a single uniform 256-spinor toroidal microcolumn tile ('1 Mote')."""

    n_spinors: int = 256
    router_bus_l2_bytes: int = 1_048_576  # 1.0 MiB pinned Thalamus/WaveBus/Callosum/OpAL*
    mote_hot_bytes: int = 8_192           # 8 KiB hot tile (4 KiB Psi + 1 KiB meta + 3 KiB local NF4)
    k_active: int = 256                   # Active columns per tick (65,536 firing neurons/tick)
    l2_budget_bytes: int = DEFAULT_L2_BUDGET_BYTES
    phi_min: float = 0.04                 # Stage-II sub-unit lower bound (Tori Omega space)
    phi_max: float = 0.96                 # Stage-II sub-unit upper bound (guarantees w_quad >= 0.0384)
    bytes_per_neuron_nf4: int = 32        # Rich active/warm fan-in budget
    bytes_per_neuron_quiescent_nf4: int = 10  # Compact resting chord+bus tile

    @property
    def active_column_bytes(self) -> int:
        return self.k_active * self.mote_hot_bytes

    @property
    def total_active_l2_bytes(self) -> int:
        return self.router_bus_l2_bytes + self.active_column_bytes

    @property
    def min_quadrature_throat(self) -> float:
        return min(
            self.phi_min * (1.0 - self.phi_min),
            self.phi_max * (1.0 - self.phi_max),
        )

    def fits_l2_budget(self) -> bool:
        return (
            self.router_bus_l2_bytes <= 1_048_576
            and self.k_active <= 256
            and self.mote_hot_bytes <= 8_192
            and self.total_active_l2_bytes <= self.l2_budget_bytes
        )


@dataclass(frozen=True)
class ToriSeedConfig:
    """Neonatal seed, full-cortex + motor-seed growth targets, and bilateral homeostat for Tori."""

    mind_name: str = "Tori"
    full_name: str = "Toroidal Omega Resonant Intelligence"
    initial_motes: int = 256              # 65,536 neonatal spinors (< 2 MiB active footprint)
    d_left: float = 5.0 / 64.0            # Left hemisphere H_L asymmetry (PC #1 / cuda:0)
    d_right: float = 0.0                  # Right hemisphere H_R reference (PC #2 / cuda:1)
    freq_symmetry_break: float = 0.035    # +/- 3.5% daughter carrier detuning on mitotic bud
    basal_atp_cost_per_mote: float = 1.0
    atp_supply_budget: float = 10_000.0
    syndrome_threshold: float = 0.15      # Sigma_bilat threshold triggering EpistemicQuestion
    phase1_growth_ceiling_neurons: int = PHASE1_TARGET_BRAIN_NEURONS
    motor_seed_ceiling_neurons: int = PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS
    subsystems: Tuple[str, ...] = BRAIN_SUBSYSTEM_ARCHITECTURE
    cradle: SensoryVocalCradleSpec = SensoryVocalCradleSpec()
    column_spec: MoteColumnSpec = MoteColumnSpec()

    @property
    def neonatal_neuron_count(self) -> int:
        return self.initial_motes * self.column_spec.n_spinors

    @property
    def max_awake_motes_under_atp(self) -> int:
        return int(self.atp_supply_budget // self.basal_atp_cost_per_mote)


def symmetric_bud_mote_state(
    psi_parent: torch.Tensor,
    w_out_parent: torch.Tensor,
    omega_parent: torch.Tensor,
    freq_break: float = 0.035,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Perform exact Step-0 zero-shock gyrencephalic k -> 2k mitotic budding of a Mote.

    Returns (psi_a, psi_b, w_out_a, w_out_b, omega_a, omega_b):
      - Daughter spinor states match parent at Step 0.
      - Daughter outgoing weights halve identically (w_a + w_b == w_parent) -> 0 readout shock.
      - Daughter carrier frequencies break symmetry by +/- freq_break so daughters specialize.
    """
    psi_a = psi_parent.clone()
    psi_b = psi_parent.clone()
    w_out_a = 0.5 * w_out_parent
    w_out_b = 0.5 * w_out_parent
    omega_a = omega_parent * (1.0 - freq_break)
    omega_b = omega_parent * (1.0 + freq_break)
    return psi_a, psi_b, w_out_a, w_out_b, omega_a, omega_b
