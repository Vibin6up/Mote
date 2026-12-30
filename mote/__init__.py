# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Mote: Mixture of Toroidal Experts (home of Tori — Toroidal Omega Resonant Intelligence)."""

from mote.column_spec import (
    BRAIN_SUBSYSTEM_ARCHITECTURE,
    DEFAULT_L2_BUDGET_BYTES,
    HUMAN_CEREBRAL_CORTEX_NEURONS,
    HUMAN_SUPPORTING_SUBCORTEX_NEURONS,
    HUMAN_WHOLE_BRAIN_NEURONS,
    PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS,
    PHASE1_TARGET_BRAIN_NEURONS,
    MoteColumnSpec,
    SensoryVocalCradleSpec,
    ToriSeedConfig,
    symmetric_bud_mote_state,
)
from mote.topology import (
    C6320P_VALID_DIMM_COUNTS,
    C6320pSledSpec,
    ClusterTopology,
    DualChannelLanQoSSpec,
    WorkstationNodeSpec,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BRAIN_SUBSYSTEM_ARCHITECTURE",
    "C6320P_VALID_DIMM_COUNTS",
    "C6320pSledSpec",
    "ClusterTopology",
    "DEFAULT_L2_BUDGET_BYTES",
    "DualChannelLanQoSSpec",
    "HUMAN_CEREBRAL_CORTEX_NEURONS",
    "HUMAN_SUPPORTING_SUBCORTEX_NEURONS",
    "HUMAN_WHOLE_BRAIN_NEURONS",
    "MoteColumnSpec",
    "PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS",
    "PHASE1_TARGET_BRAIN_NEURONS",
    "SensoryVocalCradleSpec",
    "ToriSeedConfig",
    "WorkstationNodeSpec",
    "symmetric_bud_mote_state",
]
