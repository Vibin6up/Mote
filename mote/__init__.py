# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Mote: Mixture of Toroidal Experts (home of Tori — Toroidal Omega Resonant Intelligence)."""

from mote.column_spec import (
    BRAIN_SUBSYSTEM_ARCHITECTURE,
    CANONICAL_VOCAL_TRACT_12DOF,
    DEFAULT_L2_BUDGET_BYTES,
    GA102_L2_WAY_BYTES,
    GA102_PINNED_TIER0_WAYS,
    HUMAN_CEREBRAL_CORTEX_NEURONS,
    HUMAN_SUPPORTING_SUBCORTEX_NEURONS,
    HUMAN_WHOLE_BRAIN_NEURONS,
    LAMINAR_8WARP_LAYOUT,
    MICROCIRCUIT_ARCHETYPES,
    MOTE_ACTIVE_BYTES,
    MOTE_QUIESCENT_BYTES,
    PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS,
    PHASE1_TARGET_BRAIN_NEURONS,
    MoteColumnSpec,
    SensoryVocalCradleSpec,
    Tier0L2ControlPlaneSpec,
    ToriSeedConfig,
    VocalTractPlantSpec,
    compute_learning_progress_curiosity,
    symmetric_bud_mote_state,
    turrigiano_scale_step,
)
from mote.topology import (
    C6320P_VALID_DIMM_COUNTS,
    C6320pSledSpec,
    ClusterTopology,
    DualChannelLanQoSSpec,
    WorkstationNodeSpec,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "BRAIN_SUBSYSTEM_ARCHITECTURE",
    "C6320P_VALID_DIMM_COUNTS",
    "C6320pSledSpec",
    "CANONICAL_VOCAL_TRACT_12DOF",
    "ClusterTopology",
    "DEFAULT_L2_BUDGET_BYTES",
    "DualChannelLanQoSSpec",
    "GA102_L2_WAY_BYTES",
    "GA102_PINNED_TIER0_WAYS",
    "HUMAN_CEREBRAL_CORTEX_NEURONS",
    "HUMAN_SUPPORTING_SUBCORTEX_NEURONS",
    "HUMAN_WHOLE_BRAIN_NEURONS",
    "LAMINAR_8WARP_LAYOUT",
    "MICROCIRCUIT_ARCHETYPES",
    "MOTE_ACTIVE_BYTES",
    "MOTE_QUIESCENT_BYTES",
    "MoteColumnSpec",
    "PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS",
    "PHASE1_TARGET_BRAIN_NEURONS",
    "SensoryVocalCradleSpec",
    "Tier0L2ControlPlaneSpec",
    "ToriSeedConfig",
    "VocalTractPlantSpec",
    "WorkstationNodeSpec",
    "compute_learning_progress_curiosity",
    "symmetric_bud_mote_state",
    "turrigiano_scale_step",
]
