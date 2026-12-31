# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Mote v0.2.0: 8-warp laminar column spec, Tier-0 L2 control plane, 12-DOF vocal tract & curiosity."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

MOTE_SUBSTRATE_VERSION: str = "1.1.0"

# GA102 (RTX 3090 SM_86) hardware L2 limits (verified live on silicon):
# Total L2 = 6.000 MiB (16 ways x 393,216 B); MaxPersistingL2CacheSize = 4.125 MiB (11 ways).
GA102_L2_WAY_BYTES: int = 393_216
GA102_PINNED_TIER0_WAYS: int = 3  # 1,179,648 B (1.125 MiB), leaving 13 ways (4.875 MiB) for streaming
DEFAULT_L2_BUDGET_BYTES: int = 4_325_376  # 4.125 MiB exact GA102 max persisting L2

TILE_FORMAT_V1: str = "v1_fp32"
TILE_FORMAT_V2_POST_FP32: str = "v2_post_fp32"
TILE_FORMAT_V2_FULL_NF4_86B: str = "v2_full_nf4_86b"
TILE_FORMAT_V3_GENOMIC_TERNARY: str = "v3_genomic_ternary"
TILE_FORMAT_V3_HYBRID_PFC_NF4: str = "v3_hybrid_pfc_nf4"
V2_ACTIVE_TILE_FORMATS: Tuple[str, ...] = (
    TILE_FORMAT_V2_POST_FP32,
    TILE_FORMAT_V2_FULL_NF4_86B,
    TILE_FORMAT_V3_GENOMIC_TERNARY,
    TILE_FORMAT_V3_HYBRID_PFC_NF4,
)
VALID_TILE_FORMATS: Tuple[str, ...] = (TILE_FORMAT_V1,) + V2_ACTIVE_TILE_FORMATS

MOTE_ACTIVE_BYTES: int = 8_192        # v1 32.0 B/neuron active tile
MOTE_QUIESCENT_BYTES: int = 2_560     # v1 10.0 B/neuron resting int8x4 + chord tile
MOTE_V2_ACTIVE_BYTES: int = 4_096     # v2/v3 Post-FP32 16.0 B/neuron active tile
MOTE_V2_QUIESCENT_BYTES: int = 1_536  # v2 Post-FP32 6.0 B/neuron lossless quiescent tile
MOTE_V3_QUIESCENT_BYTES: int = 768    # v3 Genomic-Ternary 3.0 B/neuron (320+384+64) warm tile
MOTE_V2_K_ACTIVE_MAX: int = 512       # v2/v3 doubles GA102 pinned L2 active budget (131,072 neurons/tick)

# Reference human neuron counts (Herculano-Houzel & Azevedo, J. Comp. Neurol. 2009)
HUMAN_CEREBRAL_CORTEX_NEURONS: int = 16_340_000_000
HUMAN_SUPPORTING_SUBCORTEX_NEURONS: int = 690_000_000
HUMAN_CEREBELLUM_NEURONS: int = 69_030_000_000
PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS: int = 50_000_000
PHASE1_TARGET_BRAIN_NEURONS: int = (
    HUMAN_CEREBRAL_CORTEX_NEURONS
    + HUMAN_SUPPORTING_SUBCORTEX_NEURONS
    + PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS
)  # 17,080,000,000
HUMAN_WHOLE_BRAIN_NEURONS: int = 86_060_000_000
HUMAN_WHOLE_BRAIN_86_11B_NEURONS: int = (
    PHASE1_TARGET_BRAIN_NEURONS + HUMAN_CEREBELLUM_NEURONS
)  # 86,110,000,000 (full 17.08B cortex/subcortex/seed + 69.03B cerebellum)


def auto_select_whole_brain_tile_mode(
    available_cluster_ram_gib: float,
    *,
    prefer_hybrid_below_160: bool = False,
) -> str:
    """Auto-select whole-brain warm slab format from available cluster DDR RAM (GiB).

    - >= 160 GiB available (e.g., 192 GiB = 128 + 64 GiB): `v2_full_nf4_86b` (Full-NF4 128.29 GiB)
    - >= 132 GiB and `prefer_hybrid_below_160`: `v3_hybrid_pfc_nf4` (NF4 PFC/HPC/GNW + 768 B rest;
      cold 2 MiB extents pack at ~101.40 GiB, uniform warm slots reserve up to 128.29 GiB)
    - Otherwise (e.g., 2x64 GiB = ~109 GiB avail or solo 128 GiB): `v3_genomic_ternary` (88.25 GiB)
    """
    avail = float(available_cluster_ram_gib)
    if avail >= 160.0:
        return TILE_FORMAT_V2_FULL_NF4_86B
    if prefer_hybrid_below_160 and avail >= 132.0:
        return TILE_FORMAT_V3_HYBRID_PFC_NF4
    return TILE_FORMAT_V3_GENOMIC_TERNARY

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

# Zero-divergence 8-warp (8 x 32 = 256 spinors) canonical laminar microcircuit (3:1 E/I ratio)
LAMINAR_8WARP_LAYOUT: Tuple[Tuple[str, int, int, str], ...] = (
    ("L4_granular_input", 0, 64, "excitatory"),
    ("L2_3_ff_gamma_error", 64, 128, "excitatory"),
    ("L5a_5b_bac_beta_output", 128, 160, "excitatory"),
    ("L6a_6b_precision_orexin", 160, 192, "excitatory"),
    ("PV_fast_spiking_shunt", 192, 224, "inhibitory"),
    ("SST_apical_surround", 224, 240, "inhibitory"),
    ("VIP_disinhibitory_gate", 240, 256, "inhibitory"),
)

# 2-bit header archetype dispatch inside the uniform 8,192 B Mote tile
MICROCIRCUIT_ARCHETYPES: Tuple[str, ...] = (
    "neocortex_6l",
    "allocortex_hpc_dg_ca3_ca1",
    "cerebellar_feedforward_microzone",
    "striatal_opal_d1_d2",
)

# Stable, backend-agnostic 12-DOF physiological vocal tract interface (DIVA articulatory bus)
CANONICAL_VOCAL_TRACT_12DOF: Tuple[str, ...] = (
    "f0_log_pitch",
    "subglottal_lung_pressure",
    "glottal_adduction_voicing",
    "vocal_fold_tension_breathiness",
    "jaw_open",
    "tongue_body_front_back",
    "tongue_body_high_low",
    "tongue_tip_constriction",
    "lip_aperture",
    "lip_protrusion_rounding",
    "velum_nasal_port",
    "pharynx_width",
)


@dataclass(frozen=True)
class VocalTractPlantSpec:
    """Upgradeable 12-DOF Virtual Vocal Tract + virtual sidetone loopback specification."""

    dof: int = 12
    controls: Tuple[str, ...] = CANONICAL_VOCAL_TRACT_12DOF
    active_backend: str = "waveguide_1d_v1"
    supported_backends: Tuple[str, ...] = (
        "waveguide_1d_v1",
        "kelly_lochbaum_1d_v2",
        "aero_acoustic_2d_v2",
        "human_fidelity_3d_v3",
    )
    virtual_sidetone_delay_ms: float = 22.0  # Realistic human mouth-to-ear micro-delay (15-30 ms)
    sidetone_attenuation_gain: float = 0.35  # Partial Eliades & Wang attenuation (never erasure)
    crus1_2_delay_taps: int = 12             # 300 ms @ 40 Hz adaptive delay-line filter
    mic_hardware_aec_anti_howl: bool = True  # Cleans raw room speaker bleed; sidetone tee feeds self-hearing

    def __post_init__(self) -> None:
        if len(self.controls) != self.dof:
            raise ValueError(f"Expected {self.dof} vocal controls, got {len(self.controls)}.")
        if self.active_backend not in self.supported_backends:
            raise ValueError(f"Unknown vocal tract backend: {self.active_backend!r}.")
        if not (10.0 <= self.virtual_sidetone_delay_ms <= 45.0):
            raise ValueError("virtual_sidetone_delay_ms should lie in [10, 45] ms.")
        if not (0.1 <= self.sidetone_attenuation_gain <= 0.8):
            raise ValueError("sidetone_attenuation_gain should attenuate partially in [0.1, 0.8].")


@dataclass(frozen=True)
class Tier0L2ControlPlaneSpec:
    """Exact 818 KiB (837,632 B) pinned contiguous Tier-0 L2 control plane."""

    areal_dual_band_cavities_bytes: int = 262_144   # 64 areas x 128 SU(2) x 2 bands (FF_g, FB_b) x fp32x4
    global_workspace_callosum_bytes: int = 49_152   # GNW (16 KiB) + Callosum RX/TX (32 KiB)
    inter_areal_white_matter_bytes: int = 34_816    # 64x64 myelin/delay/SLN + matrix L1 gain + astro
    pkm_thalamic_router_bytes: int = 262_144        # 3 x 1024 x 42 fp16 codebooks (252 KiB padded to 256 KiB)
    lisman_idiart_theta_gamma_wm_bytes: int = 65_536  # 8 nested gamma slots x 512 SU(2) x 16 B
    btsp_eligibility_ring_bytes: int = 131_072      # 128 ticks (3.2 s @ 40 Hz) paging-safe eligibility ring
    topographic_opal_sc_crus_rrns_bytes: int = 32_768  # 64-ch OpAL*/STN + SC + RNS + entity/Sigma_bilat
    pkm_codebook_size: int = 1_024
    pkm_codebooks: int = 3
    trn_floor_quotas: Tuple[Tuple[str, int], ...] = (
        ("a1_mgn_hearing", 32),
        ("v1_it_sc_vision", 48),
        ("diva_crus_vocal", 24),
        ("open_association_dmn", 152),
    )

    @property
    def total_bytes(self) -> int:
        return (
            self.areal_dual_band_cavities_bytes
            + self.global_workspace_callosum_bytes
            + self.inter_areal_white_matter_bytes
            + self.pkm_thalamic_router_bytes
            + self.lisman_idiart_theta_gamma_wm_bytes
            + self.btsp_eligibility_ring_bytes
            + self.topographic_opal_sc_crus_rrns_bytes
        )

    @property
    def pkm_addressable_motes(self) -> int:
        return self.pkm_codebook_size ** self.pkm_codebooks

    @property
    def trn_quota_sum(self) -> int:
        return sum(q for _, q in self.trn_floor_quotas)

    def is_valid(self) -> bool:
        return (
            self.total_bytes <= 1_048_576
            and self.total_bytes <= GA102_PINNED_TIER0_WAYS * GA102_L2_WAY_BYTES
            and self.pkm_addressable_motes >= 1_073_741_824
            and self.trn_quota_sum == 256
        )


@dataclass(frozen=True)
class EntityBondPersistenceSpec:
    """Bond-strengthened heavy-tailed power-law retention for pSTS/ATL/FFA face+voice holons.

    Inspired by Bahrick's 'permastore' and Wixted & Ebbesen power-law forgetting: fleeting
    strangers decay in days/weeks, acquaintances last months to a year+, and deeply bonded
    people crystallize across NREM/PNN consolidation to persist for years/decades — while
    remaining immediately deletable via explicit household 0600 `forget(entity_id)`.
    """

    stranger_base_tau_days: float = 7.0
    linear_bond_days: float = 30.0
    quadratic_bond_days: float = 90.0
    power_law_exponent: float = 0.35
    pnn_crystallization_bond_threshold: float = 5.0

    def half_life_scale_days(self, bond_score: float) -> float:
        b = max(0.0, float(bond_score))
        return (
            self.stranger_base_tau_days
            + self.linear_bond_days * b
            + self.quadratic_bond_days * b * b
        )

    def retention_strength(self, elapsed_absence_days: float, bond_score: float) -> float:
        days = max(0.0, float(elapsed_absence_days))
        tau = self.half_life_scale_days(bond_score)
        return (1.0 + days / tau) ** (-self.power_law_exponent)


@dataclass(frozen=True)
class SensoryVocalCradleSpec:
    """Live Phase-1 communication and learning organs attached to Tori."""

    microphone_ears: bool = True
    speaker_voice_with_corollary_discharge: bool = True
    camera_foveated_vision: bool = True
    virtual_motor_efference_bus: bool = True
    audio_sample_rate_hz: int = 24_000
    camera_fovea_crop_px: int = 256
    vocal_plant: VocalTractPlantSpec = VocalTractPlantSpec()


@dataclass(frozen=True)
class MoteColumnSpec:
    """Exact byte-accounted anatomy of one 256-spinor 8-warp laminar toroidal microcolumn.

    Default `tile_format="v1_fp32"` keeps the immutable 8,192 B / 2,560 B layout (`k_active=256`).
    Opt-in `tile_format="v2_post_fp32"` selects the QCPF v1.4.0 post-FP32 4,096 B / 1,536 B
    layout (`k_active=512`, 131,072 firing neurons/tick inside GA102 pinned L2).
    """

    n_spinors: int = 256
    tile_format: str = TILE_FORMAT_V1
    # Active tile exact layout:
    #   v1: 4,096 (fp32x4) + 1,024 (meta) + 3,072 (NF4) = 8,192 B (32 B/n)
    #   v2: 2,048 (BF16x4) + 1,024 (24b NF4 + 8b d_omega) + 1,024 (FP16/meta/Moose) = 4,096 B (16 B/n)
    active_psi_bytes: int = -1
    active_meta_bytes: int = -1
    active_nf4_bytes: int = -1
    # Quiescent tile exact layout:
    #   v1: 1,024 (int8x4) + 128 (header) + 1,408 (NF4) + 0 = 2,560 B (10 B/n)
    #   v2: 512 (16-bit spinor) + 768 (24-bit NF4) + 192 (6-bit d_omega) + 64 (header) = 1,536 B (6 B/n)
    quiescent_psi_int8_bytes: int = -1
    quiescent_header_bytes: int = -1
    quiescent_nf4_bytes: int = -1
    quiescent_d_omega_bytes: int = -1
    # Awake two-timescale plasticity overlay (VRAM-only on <= 10,000 awake Motes = ~30 MiB)
    awake_bf16_overlay_bytes_per_mote: int = 3_072
    # Runtime L2 / scheduling limits
    router_bus_l2_bytes: int = 1_048_576  # <= 3 GA102 L2 ways (1,179,648 B)
    k_active: int = -1                    # Default 256 (v1) / 512 (v2)
    l2_budget_bytes: int = DEFAULT_L2_BUDGET_BYTES  # 4,325,376 B (4.125 MiB GA102 max persisting)
    phi_min: float = 0.04                 # Stage-II sub-unit lower bound (Tori Omega space)
    phi_max: float = 0.96                 # Stage-II sub-unit upper bound (w_quad >= 0.0384)
    bytes_per_neuron_nf4: int = -1
    bytes_per_neuron_quiescent_nf4: int = -1
    nf4_packing_layout: str = "uint32_lane_interleaved_vpermps"  # Pure AVX-512F + CUDA identical
    control_plane: Tier0L2ControlPlaneSpec = Tier0L2ControlPlaneSpec()

    def __post_init__(self) -> None:
        if self.tile_format not in VALID_TILE_FORMATS:
            raise ValueError(
                f"Unknown tile_format {self.tile_format!r}; expected one of {VALID_TILE_FORMATS}."
            )
        if self.tile_format in (TILE_FORMAT_V3_GENOMIC_TERNARY, TILE_FORMAT_V3_HYBRID_PFC_NF4):
            defaults = {
                "active_psi_bytes": 2_048,
                "active_meta_bytes": 1_024,
                "active_nf4_bytes": 1_024,
                "quiescent_psi_int8_bytes": 384,
                "quiescent_nf4_bytes": 320,
                "quiescent_d_omega_bytes": 0,
                "quiescent_header_bytes": 64,
                "k_active": MOTE_V2_K_ACTIVE_MAX,
                "bytes_per_neuron_nf4": 16,
                "bytes_per_neuron_quiescent_nf4": 3,
            }
        elif self.tile_format in (TILE_FORMAT_V2_POST_FP32, TILE_FORMAT_V2_FULL_NF4_86B):
            defaults = {
                "active_psi_bytes": 2_048,
                "active_meta_bytes": 1_024,
                "active_nf4_bytes": 1_024,
                "quiescent_psi_int8_bytes": 512,
                "quiescent_nf4_bytes": 768,
                "quiescent_d_omega_bytes": 192,
                "quiescent_header_bytes": 64,
                "k_active": MOTE_V2_K_ACTIVE_MAX,
                "bytes_per_neuron_nf4": 16,
                "bytes_per_neuron_quiescent_nf4": 6,
            }
        else:
            defaults = {
                "active_psi_bytes": 4_096,
                "active_meta_bytes": 1_024,
                "active_nf4_bytes": 3_072,
                "quiescent_psi_int8_bytes": 1_024,
                "quiescent_header_bytes": 128,
                "quiescent_nf4_bytes": 1_408,
                "quiescent_d_omega_bytes": 0,
                "k_active": 256,
                "bytes_per_neuron_nf4": 32,
                "bytes_per_neuron_quiescent_nf4": 10,
            }
        for field_name, val in defaults.items():
            cur = getattr(self, field_name)
            if cur == -1:
                object.__setattr__(self, field_name, val)
            elif cur < -1:
                raise ValueError(f"{field_name} must be non-negative (or -1 for default), got {cur}.")

    @property
    def mote_hot_bytes(self) -> int:
        return self.active_psi_bytes + self.active_meta_bytes + self.active_nf4_bytes

    @property
    def mote_quiescent_bytes(self) -> int:
        return (
            self.quiescent_psi_int8_bytes
            + self.quiescent_header_bytes
            + self.quiescent_nf4_bytes
            + self.quiescent_d_omega_bytes
        )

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
        if self.tile_format in (TILE_FORMAT_V3_GENOMIC_TERNARY, TILE_FORMAT_V3_HYBRID_PFC_NF4):
            bytes_ok = (
                self.mote_hot_bytes == MOTE_V2_ACTIVE_BYTES
                and self.mote_quiescent_bytes == MOTE_V3_QUIESCENT_BYTES
                and 1 <= self.k_active <= MOTE_V2_K_ACTIVE_MAX
            )
        elif self.tile_format in (TILE_FORMAT_V2_POST_FP32, TILE_FORMAT_V2_FULL_NF4_86B):
            bytes_ok = (
                self.mote_hot_bytes == MOTE_V2_ACTIVE_BYTES
                and self.mote_quiescent_bytes == MOTE_V2_QUIESCENT_BYTES
                and 1 <= self.k_active <= MOTE_V2_K_ACTIVE_MAX
            )
        else:
            bytes_ok = (
                self.mote_hot_bytes == MOTE_ACTIVE_BYTES
                and self.mote_quiescent_bytes == MOTE_QUIESCENT_BYTES
                and 1 <= self.k_active <= 256
            )
        return (
            bytes_ok
            and self.router_bus_l2_bytes <= GA102_PINNED_TIER0_WAYS * GA102_L2_WAY_BYTES
            and self.active_column_bytes <= (16 - GA102_PINNED_TIER0_WAYS) * GA102_L2_WAY_BYTES
            and self.total_active_l2_bytes <= self.l2_budget_bytes
            and self.control_plane.is_valid()
        )


@dataclass(frozen=True)
class ToriSeedConfig:
    """Neonatal seed, full-cortex + motor-seed growth targets, and bilateral homeostat for Tori."""

    mind_name: str = "Tori"
    full_name: str = "Toroidal Omega Resonant Intelligence"
    initial_motes: int = 256              # 65,536 neonatal spinors (< 2 MiB active footprint)
    d_left: float = 5.0 / 64.0            # Left hemisphere H_L asymmetry (PC #1 / cuda:0)
    d_right: float = 0.0                  # Right hemisphere H_R reference (PC #2 / cuda:1)
    freq_symmetry_break: float = 0.035    # Base +/- 3.5% detuning scaled by 1/sqrt(1 + gen)
    omega_band_bounds: Tuple[float, float] = (0.5, 2.0)  # Band-clamped physiological envelope
    basal_atp_cost_per_mote: float = 1.0  # Applies to awake BF16-plastic Motes; quiescent cost = 0.0
    atp_supply_budget: float = 10_000.0   # Auto-hibernation keeps N_awake <= 10K while N_total -> 66.7M+
    syndrome_threshold: float = 0.15      # Sigma_bilat threshold triggering EpistemicQuestion
    target_branching_ratio: Tuple[float, float] = (0.98, 0.998)
    phase1_growth_ceiling_neurons: int = PHASE1_TARGET_BRAIN_NEURONS
    motor_seed_ceiling_neurons: int = PHASE1_MOTOR_EMBODIMENT_SEED_NEURONS
    subsystems: Tuple[str, ...] = BRAIN_SUBSYSTEM_ARCHITECTURE
    cradle: SensoryVocalCradleSpec = SensoryVocalCradleSpec()
    entity_memory: EntityBondPersistenceSpec = EntityBondPersistenceSpec()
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
    generation: int = 0,
    omega_bounds: Tuple[float, float] = (0.5, 2.0),
    scale_out_fp16: Optional[torch.Tensor] = None,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
]:
    """Perform exact Step-0 zero-shock gyrencephalic k -> 2k mitotic budding of a Mote.

    - Daughter spinor states clone parent identically at Step 0.
    - When `scale_out_fp16` is supplied (Group-32 NF4 mode), daughter 4-bit weights stay
      bit-identical and ONLY the `fp16` group scale halves (`0.5 * scale_out_fp16`), yielding
      exact zero quantization shock. Otherwise `w_out_parent` is halved directly.
    - Carrier frequencies detune with band-clamped `freq_break / sqrt(1 + generation)` so
      18+ mitotic generations stay strictly inside physiological theta/gamma bands.
    """
    psi_a = psi_parent.clone()
    psi_b = psi_parent.clone()
    if scale_out_fp16 is not None:
        w_out_a = w_out_parent.clone()
        w_out_b = w_out_parent.clone()
        scale_a: Optional[torch.Tensor] = (0.5 * scale_out_fp16).to(scale_out_fp16.dtype)
        scale_b: Optional[torch.Tensor] = (0.5 * scale_out_fp16).to(scale_out_fp16.dtype)
    else:
        w_out_a = 0.5 * w_out_parent
        w_out_b = 0.5 * w_out_parent
        scale_a = None
        scale_b = None

    detune = freq_break / math.sqrt(1.0 + max(0, generation))
    lo, hi = omega_bounds
    omega_a = torch.clamp(omega_parent * (1.0 - detune), min=lo, max=hi)
    omega_b = torch.clamp(omega_parent * (1.0 + detune), min=lo, max=hi)
    return psi_a, psi_b, w_out_a, w_out_b, omega_a, omega_b, scale_a, scale_b


def compute_learning_progress_curiosity(
    err_slow: torch.Tensor,
    err_fast: torch.Tensor,
) -> torch.Tensor:
    """Dual-EMA Learning Progress (Oudeyer / Schmidhuber): max(0, err_slow - err_fast).

    Yields identically 0 on both stationary white noise / mic hiss and dark-room silence,
    and positive intrinsic reward strictly when prediction error is actively improving.
    """
    return torch.clamp_min(err_slow - err_fast, 0.0)


def turrigiano_scale_step(
    scale_fp16: torch.Tensor,
    phi_ema: torch.Tensor,
    phi_target: float = 0.35,
    kappa: float = 0.05,
    scale_bounds: Tuple[float, float] = (1e-4, 16.0),
) -> torch.Tensor:
    """Multiplicative Turrigiano homeostasis applied strictly to NF4 fp16 group scales.

    Restores specialized daughter columns back from 2^-g halving without touching 4-bit nibbles.
    """
    gain = torch.exp(kappa * (phi_target - phi_ema.float()))
    updated = torch.clamp(scale_fp16.float() * gain, min=scale_bounds[0], max=scale_bounds[1])
    return updated.to(scale_fp16.dtype)
