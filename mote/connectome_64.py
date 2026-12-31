# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Full 64-area anatomical connectome, exact 34,816 B Tier-0 white-matter map & SLN delay ring.

Sprint B1 (Gate B-01) for Tori's Phase-1 brain blueprint:
  - Canonical 64-area parcellation (`area_idx = 0..63`) matching `TORI_BRAIN_BLUEPRINT.md`
  - Exact 34,816 B memory-mapped view over `Tier0ControlPlane.white_matter_raw` (0 B extra L2)
  - Directed Markov-Kennedy SLN-routed 8-tick FF_gamma / FB_beta conduction delay ring
  - Zero-SFU rational shunt `psi / (1 + kappa * ||psi||^2)` guaranteeing bounded energy
  - Hierarchical Hensch PNN critical-period maturation cascade
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor

WHITE_MATTER_TOTAL_BYTES = 34_816

# Exact field byte offsets inside the 34,816 B Tier-0 white-matter region:
#   [0:8192]      w_tract_fp16       (64, 64) float16  8,192 B
#   [8192:16384]  sln_fp16           (64, 64) float16  8,192 B
#   [16384:24576] myelin_gain_fp16   (64, 64) float16  8,192 B
#   [24576:28672] delay_ticks_u8     (64, 64) uint8    4,096 B
#   [28672:28736] hierarchy_u8       (64,)    uint8       64 B
#   [28736:28864] matrix_l1_gain     (64,)    float16    128 B
#   [28864:28992] z_astro_fp16       (64,)    float16    128 B
#   [28992:29120] pnn_maturity_fp16  (64,)    float16    128 B
#   [29120:29248] hemisphere_bias    (64,)    float16    128 B
#   [29248:34816] reserved_meta      (5568,)  uint8    5,568 B
_OFF_W_TRACT = 0
_OFF_SLN = 8_192
_OFF_MYELIN = 16_384
_OFF_DELAY = 24_576
_OFF_HIER = 28_672
_OFF_MATRIX_L1 = 28_736
_OFF_Z_ASTRO = 28_864
_OFF_PNN = 28_992
_OFF_HEMI_BIAS = 29_120
_OFF_RESERVED = 29_248

MOTOR_SEED_AREA_IDS: Tuple[int, ...] = (28, 29, 63)


@dataclass(frozen=True)
class CorticalAreaSpec:
    area_idx: int
    name: str
    archetype: int       # 0=neocortex_6l, 1=allocortex_hpc, 2=cerebellar_ff, 3=striatal_opal
    lateralization: str  # "L", "R", "B"
    hierarchy: int       # 0..7
    subsystem: str       # PKM/TRN floor-quota bucket name
    role: str

    @property
    def hemisphere_bias(self) -> float:
        if self.lateralization == "L":
            return -1.0
        if self.lateralization == "R":
            return 1.0
        return 0.0


CANONICAL_64_AREAS: Tuple[CorticalAreaSpec, ...] = (
    # Visual ventral & dorsal hierarchy (0..11)
    CorticalAreaSpec(0, "V1_foveal", 0, "B", 0, "v1_it_sc_vision", "High-res SC-steered foveal edges & color contrast"),
    CorticalAreaSpec(1, "V1_periph", 0, "B", 0, "v1_it_sc_vision", "Peripheral layout, luminance onset & salience"),
    CorticalAreaSpec(2, "V2", 0, "B", 1, "v1_it_sc_vision", "Contours, texture junctions & border ownership"),
    CorticalAreaSpec(3, "V3", 0, "R", 1, "v1_it_sc_vision", "Dynamic form & global contour orientation"),
    CorticalAreaSpec(4, "V4", 0, "R", 2, "v1_it_sc_vision", "Color constancy, curvature & object parts"),
    CorticalAreaSpec(5, "TEO", 0, "B", 3, "v1_it_sc_vision", "Posterior inferotemporal part conjunctions"),
    CorticalAreaSpec(6, "TE", 0, "B", 4, "v1_it_sc_vision", "View-invariant ventral object prototypes"),
    CorticalAreaSpec(7, "FFA", 0, "R", 4, "v1_it_sc_vision", "Face structure & persistent EntityID visual cue"),
    CorticalAreaSpec(8, "MT", 0, "R", 1, "v1_it_sc_vision", "Retinal optical flow & motion velocity"),
    CorticalAreaSpec(9, "MST", 0, "R", 2, "v1_it_sc_vision", "Optic-flow expansion/heading & ego-motion"),
    CorticalAreaSpec(10, "LIP", 0, "R", 3, "v1_it_sc_vision", "Spatial attention priority & gaze target"),
    CorticalAreaSpec(11, "FEF", 0, "B", 4, "v1_it_sc_vision", "Voluntary saccade planning & joint attention"),
    # Auditory, language & social-semantic stream (12..27)
    CorticalAreaSpec(12, "A1", 0, "B", 0, "a1_mgn_hearing", "24-band tonotopic cochlear envelope & onset"),
    CorticalAreaSpec(13, "A2_belt", 0, "B", 1, "a1_mgn_hearing", "Formant sweeps (H_L) & pitch contour (H_R)"),
    CorticalAreaSpec(14, "Parabelt", 0, "B", 2, "a1_mgn_hearing", "Auditory object grouping & stream segregation"),
    CorticalAreaSpec(15, "pSTS", 0, "R", 3, "a1_mgn_hearing", "Audiovisual speech-face synchrony & voiceprint"),
    CorticalAreaSpec(16, "STG_Wernicke_BA22", 0, "L", 3, "a1_mgn_hearing", "Phoneme-to-word sequence decoding"),
    CorticalAreaSpec(17, "SMG", 0, "L", 3, "a1_mgn_hearing", "Phonological short-term loop & syllable buffer"),
    CorticalAreaSpec(18, "AG", 0, "B", 4, "open_association_dmn", "Cross-modal semantic & spatial binding"),
    CorticalAreaSpec(19, "MTG", 0, "L", 4, "open_association_dmn", "Grounded lexical semantics & Omega meanings"),
    CorticalAreaSpec(20, "ATL_BA38", 0, "R", 5, "open_association_dmn", "Amodal entity & person conceptual hub"),
    CorticalAreaSpec(21, "TPJ_sheaf", 0, "R", 5, "open_association_dmn", "Witnessed perspective sheaves & speaker roles"),
    CorticalAreaSpec(22, "BA45", 0, "L", 5, "open_association_dmn", "Semantic retrieval, unification & selection"),
    CorticalAreaSpec(23, "BA44_Broca", 0, "L", 4, "diva_crus_vocal", "Hierarchical syntactic & utterance assembly"),
    CorticalAreaSpec(24, "IFS_GODIVA", 0, "L", 4, "diva_crus_vocal", "GODIVA competitive speech-chunk queue"),
    CorticalAreaSpec(25, "vPMC_DIVA", 0, "L", 3, "diva_crus_vocal", "DIVA inverse map to 12-DOF articulator plan"),
    CorticalAreaSpec(26, "vM1_vocal", 0, "B", 2, "diva_crus_vocal", "Final 12-DOF articulatory motor command driver"),
    CorticalAreaSpec(27, "S1_vocal_proprio", 0, "B", 1, "diva_crus_vocal", "Virtual articulatory proprioception feedback"),
    # Compact motor embodiment seeds (28..29)
    CorticalAreaSpec(28, "M1_S1_body_seed", 0, "B", 2, "open_association_dmn", "Compact 25M sensorimotor body seed"),
    CorticalAreaSpec(29, "PPC_reach_seed", 0, "R", 3, "open_association_dmn", "Compact 25M spatial reach/action seed"),
    # Executive, conflict, value & DMN (30..43)
    CorticalAreaSpec(30, "DLPFC_BA46", 0, "L", 6, "open_association_dmn", "Executive Theta-Gamma working-memory control"),
    CorticalAreaSpec(31, "DLPFC_BA9", 0, "B", 6, "open_association_dmn", "Goal decomposition & hypothesis testing"),
    CorticalAreaSpec(32, "FPC_BA10", 0, "B", 7, "open_association_dmn", "Multi-step counterfactual branching"),
    CorticalAreaSpec(33, "preSMA", 0, "L", 5, "open_association_dmn", "Action timing & turn-taking readiness"),
    CorticalAreaSpec(34, "rIFC_stop", 0, "R", 5, "open_association_dmn", "Response inhibition -> STN vocal brake"),
    CorticalAreaSpec(35, "dACC_BA32", 0, "B", 5, "open_association_dmn", "Conflict / Sigma_bilat monitor & futility"),
    CorticalAreaSpec(36, "OFC_BA11", 0, "B", 5, "open_association_dmn", "Expected value & homeostatic utility"),
    CorticalAreaSpec(37, "vmPFC", 0, "B", 6, "open_association_dmn", "Long-horizon bond value & speech gating"),
    CorticalAreaSpec(38, "aIC_insula", 0, "R", 4, "open_association_dmn", "Interoceptive hunger/thirst/thermal/sleep hub"),
    CorticalAreaSpec(39, "PCC_dmn", 0, "B", 6, "open_association_dmn", "Quiet-room Default-Mode core & timeline anchor"),
    CorticalAreaSpec(40, "Precuneus", 0, "R", 6, "open_association_dmn", "Mental-space replay & episodic reconstruction"),
    CorticalAreaSpec(41, "mPFC_dmn", 0, "B", 6, "open_association_dmn", "Self vs other boundary & silent reflection"),
    CorticalAreaSpec(42, "RSC", 0, "R", 5, "open_association_dmn", "Ego-to-allocentric frame transform"),
    CorticalAreaSpec(43, "Claustrum_GNW", 0, "B", 6, "open_association_dmn", "Global Workspace sync & top-12 L5b BAC"),
    # Hippocampal-entorhinal allocortex (44..49)
    CorticalAreaSpec(44, "LEC", 1, "B", 4, "open_association_dmn", "Lateral entorhinal what/who episodic stream"),
    CorticalAreaSpec(45, "MEC", 1, "R", 4, "open_association_dmn", "Medial entorhinal RRNS temporal-grid frame"),
    CorticalAreaSpec(46, "DG", 1, "B", 3, "open_association_dmn", "Sparse dentate pattern separation (< 2% active)"),
    CorticalAreaSpec(47, "CA3", 1, "B", 4, "open_association_dmn", "Autoassociative completion & NREM replay"),
    CorticalAreaSpec(48, "CA1_btsp", 1, "B", 4, "open_association_dmn", "128-tick BTSP novelty & world-echo gate"),
    CorticalAreaSpec(49, "Subiculum", 1, "B", 5, "open_association_dmn", "Hippocampal readout fan-out to vmPFC/PCC/Holon"),
    # Striatal OpAL* / STN-GPi (50..53)
    CorticalAreaSpec(50, "Striatum_D1", 3, "B", 4, "open_association_dmn", "OpAL* direct Go pathway"),
    CorticalAreaSpec(51, "Striatum_D2", 3, "B", 4, "open_association_dmn", "OpAL* indirect No-Go pathway"),
    CorticalAreaSpec(52, "NAcc", 3, "B", 4, "open_association_dmn", "Ventral striatum LP curiosity & drive value"),
    CorticalAreaSpec(53, "STN_GPi", 3, "B", 4, "open_association_dmn", "Hyperdirect < 50 ms brake & pallidal gate"),
    # Thalamus, SC, salience & neuromodulation (54..59)
    CorticalAreaSpec(54, "Thal_LGN_MGN", 0, "B", 0, "a1_mgn_hearing", "First-order LGN/MGN thalamic relays"),
    CorticalAreaSpec(55, "Thal_Pulvinar_MD", 0, "B", 5, "open_association_dmn", "Higher-order routing & 16-D MD bottleneck"),
    CorticalAreaSpec(56, "Thal_TRN_matrix", 0, "B", 1, "open_association_dmn", "TRN floor-quota gate & Matrix L1 gain"),
    CorticalAreaSpec(57, "SC_gaze", 0, "B", 0, "v1_it_sc_vision", "Superior colliculus salience & 2-DOF gaze"),
    CorticalAreaSpec(58, "BLA_CeA_salience", 0, "R", 3, "open_association_dmn", "Novelty precision tagging & arousal"),
    CorticalAreaSpec(59, "Neuromod_Astro", 0, "B", 0, "open_association_dmn", "DA/NE/ACh/5-HT/OXT & radial astrocyte futility"),
    # Cerebellum (60..63)
    CorticalAreaSpec(60, "CrusI_vocal_delay", 2, "L", 2, "diva_crus_vocal", "12-tap adaptive filter for 22 ms sidetone"),
    CorticalAreaSpec(61, "CrusII_cognitive", 2, "R", 3, "diva_crus_vocal", "Prosodic/conceptual forward-model timing"),
    CorticalAreaSpec(62, "Dentate_out", 2, "B", 3, "diva_crus_vocal", "Deep cerebellar output to vPMC/DLPFC/Thal"),
    CorticalAreaSpec(63, "Spinocerebellar_seed", 2, "B", 1, "open_association_dmn", "Feedforward motor-seed forward model"),
)

if len(CANONICAL_64_AREAS) != 64:
    raise AssertionError(f"Expected 64 canonical areas, got {len(CANONICAL_64_AREAS)}")

AREA_INDEX_BY_NAME: Dict[str, int] = {spec.name: spec.area_idx for spec in CANONICAL_64_AREAS}


def zero_sfu_rational_shunt(psi: Tensor, kappa: float = 0.5) -> Tensor:
    """Contractive zero-SFU rational shunt `psi / (1 + kappa * ||psi||^2)` (no LayerNorm/sqrt)."""
    k = max(0.0, float(kappa))
    if k == 0.0:
        return psi
    norm2 = (psi * psi).sum(dim=-1, keepdim=True)
    return psi / (1.0 + k * norm2)


def _quat_mul(a: Tensor, b: Tensor) -> Tensor:
    """Hamilton product (w, x, y, z) for bi-fundamental SU(2) moose link transport."""
    aw, ax, ay, az = a.unbind(dim=-1)
    bw, bx, by, bz = b.unbind(dim=-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def _quat_conj(q: Tensor) -> Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def moose_covariant_transport(u_link: Tensor, psi_src: Tensor) -> Tensor:
    """Apply bi-fundamental `SU(2)` link rotor `U_{ba} * psi_a` (hep-th/0104005)."""
    return _quat_mul(u_link.to(dtype=psi_src.dtype, device=psi_src.device), psi_src)


def moose_gauge_transform_link(g_dst: Tensor, u_link: Tensor, g_src: Tensor) -> Tensor:
    """Transform bi-fundamental link covariantly: `U'_{ba} = g_dst * U_{ba} * g_src^*`."""
    return _quat_mul(_quat_mul(g_dst, u_link), _quat_conj(g_src))


def figure8_moose_energy(
    f_stiffness: float,
    w_fulcrum: Tensor,
    l1: Tensor,
    l2: Tensor,
    r1: Tensor,
    r2: Tensor,
) -> float:
    """Figure-8 moose Laplacian energy joining H_L=(l1,l2) & H_R=(r1,r2) at Witness fulcrum w.

    Vanishes identically at `f_stiffness == 0` (isolated 4D areas), is everywhere >= 0,
    and vanishes at `f_stiffness > 0` iff all 5 sites lock to global 5D zero-mode consensus.
    """
    fs = float(f_stiffness)
    d = (
        (w_fulcrum - l1).pow(2).sum()
        + (l1 - l2).pow(2).sum()
        + (l2 - w_fulcrum).pow(2).sum()
        + (w_fulcrum - r1).pow(2).sum()
        + (r1 - r2).pow(2).sum()
        + (r2 - w_fulcrum).pow(2).sum()
    )
    return float((fs * fs) * d.item())


def moose_ring_kk_eigenvalues(n_sites: int) -> Tensor:
    """Exact discrete Kaluza-Klein ring Laplacian eigenvalues `4 sin^2(pi k / N)`."""
    n = max(2, int(n_sites))
    eye = torch.eye(n, dtype=torch.float64)
    lap = 2.0 * eye - torch.roll(eye, 1, dims=0) - torch.roll(eye, -1, dims=0)
    return torch.linalg.eigvalsh(lap).sort().values


def _sigmoid_scalar(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, float(x)))))


class WhiteMatterConnectome64:
    """Exact 34,816 B Tier-0 64-area connectome with SLN-routed 8-tick FF_gamma / FB_beta delay ring."""

    def __init__(
        self,
        backing_34816_u8: Optional[Tensor] = None,
        *,
        device: torch.device | str = "cpu",
        preserve_existing: bool = False,
    ) -> None:
        if backing_34816_u8 is None:
            self.raw_u8 = torch.zeros((WHITE_MATTER_TOTAL_BYTES,), dtype=torch.uint8, device=device)
        else:
            if backing_34816_u8.dtype != torch.uint8 or int(backing_34816_u8.numel()) != WHITE_MATTER_TOTAL_BYTES:
                raise ValueError(
                    f"Expected uint8 tensor of exact length {WHITE_MATTER_TOTAL_BYTES}, "
                    f"got dtype={backing_34816_u8.dtype}, numel={backing_34816_u8.numel()}."
                )
            self.raw_u8 = backing_34816_u8
        self.device = self.raw_u8.device

        # Exact contiguous views inside the 34,816 B Tier-0 region (0 B extra L2!)
        self.w_tract_fp16 = self.raw_u8[_OFF_W_TRACT : _OFF_SLN].view(torch.float16).view(64, 64)
        self.sln_fp16 = self.raw_u8[_OFF_SLN : _OFF_MYELIN].view(torch.float16).view(64, 64)
        self.myelin_gain_fp16 = self.raw_u8[_OFF_MYELIN : _OFF_DELAY].view(torch.float16).view(64, 64)
        self.delay_ticks_u8 = self.raw_u8[_OFF_DELAY : _OFF_HIER].view(64, 64)
        self.hierarchy_u8 = self.raw_u8[_OFF_HIER : _OFF_MATRIX_L1].view(64)
        self.matrix_l1_gain_fp16 = self.raw_u8[_OFF_MATRIX_L1 : _OFF_Z_ASTRO].view(torch.float16).view(64)
        self.z_astro_fp16 = self.raw_u8[_OFF_Z_ASTRO : _OFF_PNN].view(torch.float16).view(64)
        self.pnn_maturity_fp16 = self.raw_u8[_OFF_PNN : _OFF_HEMI_BIAS].view(torch.float16).view(64)
        self.hemisphere_bias_fp16 = self.raw_u8[_OFF_HEMI_BIAS : _OFF_RESERVED].view(torch.float16).view(64)
        self.reserved_meta = self.raw_u8[_OFF_RESERVED : WHITE_MATTER_TOTAL_BYTES]

        # 9-slot circular conduction delay rings preserve full 1..8 tick history even after write
        # (delay==8 reads (last_written_tick - 8) % 9 without colliding with the slot just written!).
        self.delay_ring_ff = torch.zeros((9, 64, 4), dtype=torch.float32, device=self.device)
        self.delay_ring_fb = torch.zeros((9, 64, 4), dtype=torch.float32, device=self.device)
        self.tick: int = 0
        self.last_written_tick: int = 0
        self.structural_mask_bool = torch.zeros((64, 64), dtype=torch.bool, device=self.device)

        # Sidecar bi-fundamental SU(2) moose link rotors (8 B = 4 x BF16 per tract) + condensate stiffness
        # (keeps Tier-0 pinned white_matter_raw byte-locked at EXACTLY 34,816 B!).
        self.moose_u_bf16 = torch.zeros((64, 64, 4), dtype=torch.bfloat16, device=self.device)
        self.moose_u_bf16[..., 0] = 1.0
        # Default stiffness 1.0 everywhere so setting one link never kills post-init plastic tracts.
        self.moose_f_fp16 = torch.ones((64, 64), dtype=torch.float16, device=self.device)
        self._moose_is_identity: bool = True

        if preserve_existing:
            self.structural_mask_bool = (self.w_tract_fp16.float().abs() > 0.0)
        else:
            self.initialize_canonical_tracts()

    @property
    def nbytes(self) -> int:
        return int(self.raw_u8.numel())

    def reset_delay_rings(self) -> None:
        self.delay_ring_ff.zero_()
        self.delay_ring_fb.zero_()
        self.tick = 0
        self.last_written_tick = 0

    def initialize_canonical_tracts(self) -> None:
        """Populate biologically grounded sparse directed tracts covering all 64 areas."""
        w = torch.zeros((64, 64), dtype=torch.float32)
        d_mat = torch.ones((64, 64), dtype=torch.uint8)
        sln = torch.full((64, 64), 0.5, dtype=torch.float32)
        myelin = torch.zeros((64, 64), dtype=torch.float32)

        def _add_edge(src: int, dst: int, weight: float, delay: int, *, bidirectional: bool = True, fb_scale: float = 0.65) -> None:
            d_clamped = max(1, min(8, int(delay)))
            w[dst, src] = max(w[dst, src].item(), float(weight))
            d_mat[dst, src] = d_clamped
            myelin[dst, src] = 1.0
            if bidirectional:
                w[src, dst] = max(w[src, dst].item(), float(weight) * fb_scale)
                d_mat[src, dst] = min(8, d_clamped + (1 if d_clamped < 8 else 0))
                myelin[src, dst] = 1.0

        # Primary sensory relays -> ventral/dorsal visual streams
        _add_edge(54, 0, 0.42, 1)
        _add_edge(54, 1, 0.36, 1)
        _add_edge(54, 12, 0.42, 1)
        _add_edge(57, 0, 0.30, 1)
        _add_edge(57, 1, 0.34, 1)
        _add_edge(57, 10, 0.28, 2)
        _add_edge(0, 2, 0.48, 1)
        _add_edge(1, 2, 0.32, 1)
        _add_edge(1, 8, 0.38, 1)
        _add_edge(2, 3, 0.34, 1)
        _add_edge(2, 4, 0.44, 1)
        _add_edge(3, 4, 0.28, 1)
        _add_edge(4, 5, 0.44, 1)
        _add_edge(5, 6, 0.46, 1)
        _add_edge(5, 7, 0.38, 2)
        _add_edge(6, 18, 0.30, 2)
        _add_edge(6, 19, 0.32, 2)
        _add_edge(6, 22, 0.36, 2)
        _add_edge(6, 23, 0.34, 2)
        _add_edge(6, 39, 0.32, 3)
        _add_edge(6, 44, 0.36, 2)
        _add_edge(7, 15, 0.38, 2)
        _add_edge(7, 20, 0.36, 2)
        _add_edge(8, 9, 0.42, 1)
        _add_edge(9, 10, 0.38, 1)
        _add_edge(10, 11, 0.38, 1)
        _add_edge(10, 29, 0.32, 2)
        _add_edge(11, 57, 0.30, 1)

        # Auditory -> language -> DIVA vocal production chain
        _add_edge(12, 13, 0.46, 1)
        _add_edge(13, 14, 0.44, 1)
        _add_edge(14, 15, 0.38, 1)
        _add_edge(14, 16, 0.46, 1)
        _add_edge(15, 20, 0.36, 2)
        _add_edge(15, 21, 0.34, 2)
        _add_edge(16, 17, 0.38, 1)
        _add_edge(16, 19, 0.40, 2)
        _add_edge(16, 23, 0.44, 2)
        _add_edge(17, 24, 0.34, 2)
        _add_edge(18, 19, 0.34, 1)
        _add_edge(18, 39, 0.30, 2)
        _add_edge(19, 20, 0.36, 2)
        _add_edge(19, 22, 0.40, 2)
        _add_edge(20, 44, 0.34, 2)
        _add_edge(21, 41, 0.34, 2)
        _add_edge(22, 23, 0.44, 1)
        _add_edge(23, 24, 0.44, 1)
        _add_edge(24, 25, 0.42, 1)
        _add_edge(25, 26, 0.46, 1)
        _add_edge(26, 27, 0.36, 1)
        _add_edge(27, 25, 0.32, 1, bidirectional=False)

        # Motor embodiment seeds (28, 29, 63)
        _add_edge(29, 28, 0.36, 2)
        _add_edge(28, 63, 0.34, 1)
        _add_edge(63, 62, 0.32, 1)

        # Executive, salience, conflict & DMN core
        _add_edge(30, 31, 0.40, 1)
        _add_edge(30, 23, 0.32, 2)
        _add_edge(30, 43, 0.34, 2)
        _add_edge(31, 32, 0.38, 2)
        _add_edge(32, 39, 0.30, 3)
        _add_edge(33, 24, 0.34, 1)
        _add_edge(33, 28, 0.28, 2)
        _add_edge(34, 53, 0.42, 1)
        _add_edge(35, 30, 0.32, 2)
        _add_edge(35, 34, 0.36, 1)
        _add_edge(35, 59, 0.30, 2)
        _add_edge(36, 37, 0.38, 1)
        _add_edge(37, 41, 0.36, 2)
        _add_edge(38, 35, 0.34, 2)
        _add_edge(38, 36, 0.32, 2)
        _add_edge(38, 58, 0.30, 2)
        _add_edge(39, 40, 0.40, 1)
        _add_edge(39, 41, 0.38, 1)
        _add_edge(39, 42, 0.36, 2)
        _add_edge(40, 42, 0.34, 1)
        _add_edge(41, 43, 0.32, 2)
        _add_edge(42, 45, 0.36, 2)
        _add_edge(43, 55, 0.38, 1)

        # Hippocampal trisynaptic loop (LEC/MEC -> DG -> CA3 -> CA1 -> Subiculum -> vmPFC/PCC/ATL)
        _add_edge(44, 46, 0.42, 1)
        _add_edge(45, 46, 0.40, 1)
        _add_edge(46, 47, 0.44, 1)
        _add_edge(47, 47, 0.24, 1, bidirectional=False)
        _add_edge(47, 48, 0.46, 1)
        _add_edge(48, 49, 0.44, 1)
        _add_edge(49, 37, 0.34, 2)
        _add_edge(49, 39, 0.36, 2)
        _add_edge(49, 20, 0.32, 2)
        _add_edge(49, 44, 0.30, 2)

        # Striatal OpAL* / STN-GPi loops
        _add_edge(30, 50, 0.34, 1)
        _add_edge(30, 51, 0.30, 1)
        _add_edge(36, 52, 0.36, 1)
        _add_edge(50, 53, 0.38, 1)
        _add_edge(51, 53, 0.34, 1)
        _add_edge(52, 50, 0.32, 1)
        _add_edge(53, 55, 0.34, 1)
        _add_edge(53, 26, 0.32, 1, bidirectional=False)

        # Thalamic relays, salience & neuromodulators
        _add_edge(55, 30, 0.32, 1)
        _add_edge(55, 22, 0.30, 1)
        _add_edge(56, 54, 0.36, 1)
        _add_edge(56, 55, 0.34, 1)
        _add_edge(58, 44, 0.30, 2)
        _add_edge(58, 52, 0.30, 2)
        _add_edge(59, 56, 0.28, 2)
        _add_edge(59, 43, 0.26, 2)

        # Cerebellar Crus I/II -> Dentate -> vPMC/DLPFC/Thal
        _add_edge(25, 60, 0.38, 1)
        _add_edge(27, 60, 0.34, 1, bidirectional=False)
        _add_edge(60, 62, 0.40, 1, bidirectional=False)
        _add_edge(13, 61, 0.32, 2, bidirectional=False)
        _add_edge(30, 61, 0.30, 2, bidirectional=False)
        _add_edge(61, 62, 0.38, 1, bidirectional=False)
        _add_edge(62, 25, 0.32, 1, bidirectional=False)
        _add_edge(62, 55, 0.32, 1, bidirectional=False)

        # Fill exact SLN ratios from cortical hierarchy differences
        hiers = [spec.hierarchy for spec in CANONICAL_64_AREAS]
        for dst in range(64):
            for src in range(64):
                sln[dst, src] = _sigmoid_scalar(1.1 * (hiers[dst] - hiers[src]))

        # Contractive row fan-in normalization (row sum <= 0.65 guarantees bounded recurrent energy)
        row_sums = w.sum(dim=1, keepdim=True)
        scale = torch.where(row_sums > 0.65, 0.65 / row_sums.clamp_min(1e-6), torch.ones_like(row_sums))
        w = w * scale

        self.w_tract_fp16.copy_(w.to(device=self.device, dtype=torch.float16))
        self.sln_fp16.copy_(sln.to(device=self.device, dtype=torch.float16))
        self.myelin_gain_fp16.copy_(myelin.to(device=self.device, dtype=torch.float16))
        self.delay_ticks_u8.copy_(d_mat.to(device=self.device, dtype=torch.uint8))
        self.hierarchy_u8.copy_(torch.tensor(hiers, dtype=torch.uint8, device=self.device))
        self.matrix_l1_gain_fp16.copy_(torch.full((64,), 0.85, dtype=torch.float16, device=self.device))
        self.z_astro_fp16.zero_()
        self.pnn_maturity_fp16.zero_()
        self.hemisphere_bias_fp16.copy_(
            torch.tensor([s.hemisphere_bias for s in CANONICAL_64_AREAS], dtype=torch.float16, device=self.device)
        )
        self.reserved_meta.zero_()
        self.structural_mask_bool = (w > 0.0).to(device=self.device)
        self.moose_u_bf16.zero_()
        self.moose_u_bf16[..., 0] = 1.0
        self.moose_f_fp16.fill_(1.0)
        self._moose_is_identity = True

    def set_moose_link(self, dst_area: int, src_area: int, u_quat_4: Tensor, *, stiffness: float = 1.0) -> None:
        """Set normalized bi-fundamental SU(2) link rotor `U_{dst, src}` (8 B BF16x4) & stiffness."""
        d, s = int(dst_area), int(src_area)
        if not (0 <= d < 64 and 0 <= s < 64):
            raise IndexError(f"Area indices must lie in [0, 63], got dst={d}, src={s}.")
        u = u_quat_4.detach().to(device=self.device, dtype=torch.float32).reshape(4)
        nrm = float(u.norm().item())
        if not math.isfinite(nrm) or nrm <= 1e-8 or not bool(torch.isfinite(u).all().item()):
            u_unit = torch.tensor([1.0, 0.0, 0.0, 0.0], device=self.device, dtype=torch.float32)
        else:
            u_unit = u / nrm
        st = float(stiffness)
        if not math.isfinite(st):
            raise ValueError(f"Moose stiffness must be finite, got {st}.")
        self.moose_u_bf16[d, s].copy_(u_unit.to(torch.bfloat16))
        self.moose_f_fp16[d, s] = torch.tensor(max(0.0, st), dtype=torch.float16, device=self.device)
        self._moose_is_identity = False

    def moose_link_bytes(self) -> int:
        """Exact byte size of bi-fundamental SU(2) link array (8 B/tract across 64x64 tracts)."""
        return int(self.moose_u_bf16.numel() * self.moose_u_bf16.element_size())

    def get_delayed_source_ff(self, src_area: int, delay: int) -> Tensor:
        """Read FF_gamma packet emitted by `src_area` exactly `delay` ticks ago (1..8)."""
        d = max(1, min(8, int(delay)))
        ring_len = int(self.delay_ring_ff.shape[0])
        slot = (self.tick - d) % ring_len
        return self.delay_ring_ff[slot, int(src_area)].clone()

    def step_delay_ring(
        self,
        l23_ff_64x4: Tensor,
        l5_fb_64x4: Tensor,
        *,
        shunt_kappa: float = 0.5,
        areal_cavities: Optional[Tensor] = None,
        cavity_mix: float = 0.35,
        zero_mask_areas: Sequence[int] = (),
    ) -> Tuple[Tensor, Tensor]:
        """Advance the 8-tick conduction ring (read-before-write for true 1..8 tick delays)."""
        ff_in = l23_ff_64x4.detach().to(device=self.device, dtype=torch.float32).reshape(64, 4)
        fb_in = l5_fb_64x4.detach().to(device=self.device, dtype=torch.float32).reshape(64, 4)
        if zero_mask_areas:
            ff_in = ff_in.clone()
            fb_in = fb_in.clone()
            for aid in zero_mask_areas:
                if 0 <= int(aid) < 64:
                    ff_in[int(aid)].zero_()
                    fb_in[int(aid)].zero_()

        # Read (tick - delay) % ring_len BEFORE overwriting slot (tick % ring_len).
        ring_len = int(self.delay_ring_ff.shape[0])
        w_eff = self.w_tract_fp16.float() * self.myelin_gain_fp16.float()
        sln = self.sln_fp16.float()
        delays = self.delay_ticks_u8.long().clamp(1, 8)
        read_slots = (self.tick - delays) % ring_len  # (64, 64)
        src_idx = torch.arange(64, device=self.device).unsqueeze(0).expand(64, 64)

        ff_delayed = self.delay_ring_ff[read_slots, src_idx]  # (64, 64, 4)
        fb_delayed = self.delay_ring_fb[read_slots, src_idx]  # (64, 64, 4)
        if not self._moose_is_identity:
            u_f = self.moose_u_bf16.float()
            f_s = self.moose_f_fp16.float().unsqueeze(-1)
            # Both ff_delayed and fb_delayed transport source s -> dst d via U_{d,s} (exact gauge covariance).
            ff_delayed = moose_covariant_transport(u_f, ff_delayed) * f_s
            fb_delayed = moose_covariant_transport(u_f, fb_delayed) * f_s

        write_slot = self.tick % ring_len
        self.delay_ring_ff[write_slot].copy_(ff_in)
        self.delay_ring_fb[write_slot].copy_(fb_in)

        i_ff = (w_eff * sln).unsqueeze(-1).mul(ff_delayed).sum(dim=1)
        g_l1 = self.matrix_l1_gain_fp16.float().unsqueeze(-1)
        i_fb = g_l1 * (w_eff * (1.0 - sln)).unsqueeze(-1).mul(fb_delayed).sum(dim=1)

        i_ff = zero_sfu_rational_shunt(i_ff, kappa=shunt_kappa)
        i_fb = zero_sfu_rational_shunt(i_fb, kappa=shunt_kappa)

        if areal_cavities is not None and cavity_mix > 0.0:
            mix = max(0.0, min(1.0, float(cavity_mix)))
            mask_set = {int(a) for a in zero_mask_areas if 0 <= int(a) < 64}
            if not mask_set:
                areal_cavities[0, :, :64, :].mul_(1.0 - mix).add_(i_ff.to(areal_cavities.device).unsqueeze(1) * mix)
                areal_cavities[1, :, :32, :].mul_(1.0 - mix).add_(i_fb.to(areal_cavities.device).unsqueeze(1) * mix)
            else:
                keep = torch.ones((64,), dtype=torch.bool, device=areal_cavities.device)
                for aid in mask_set:
                    keep[aid] = False
                idx = keep.nonzero(as_tuple=False).squeeze(-1)
                areal_cavities[0, idx, :64, :] = (
                    areal_cavities[0, idx, :64, :] * (1.0 - mix) + i_ff[idx].to(areal_cavities.device).unsqueeze(1) * mix
                )
                areal_cavities[1, idx, :32, :] = (
                    areal_cavities[1, idx, :32, :] * (1.0 - mix) + i_fb[idx].to(areal_cavities.device).unsqueeze(1) * mix
                )

        self.last_written_tick = self.tick
        self.tick += 1
        return i_ff, i_fb

    def step_pnn_critical_periods(
        self,
        area_activity_64: Tensor,
        *,
        dt: float = 0.025,
        base_rate: float = 0.002,
        upstream_gate_threshold: float = 0.35,
    ) -> Tensor:
        """Hierarchical Hensch PNN maturation: `hier > 0` accelerates once `hier - 1` matures (0 syncs)."""
        act = area_activity_64.detach().to(device=self.device, dtype=torch.float32).reshape(64).abs().clamp(0.0, 2.0)
        pnn = self.pnn_maturity_fp16.float()
        hiers = self.hierarchy_u8.long().clamp(0, 7)
        h_mask = getattr(self, "_pnn_h_mask_8x64", None)
        if h_mask is None or h_mask.device != self.device:
            levels = torch.arange(8, dtype=torch.long, device=self.device).unsqueeze(1)
            h_mask = (hiers.unsqueeze(0) == levels).to(torch.float32)
            self._pnn_h_mask_8x64 = h_mask
            self._pnn_h_counts_8 = h_mask.sum(dim=1)
        counts_8 = self._pnn_h_counts_8
        level_means = (h_mask @ pnn) / counts_8.clamp_min(1.0)
        has_level = counts_8 > 0.0
        # For hierarchy level h > 0, gate = 1.0 if level h-1 mean >= threshold (or empty), else 0.15; h == 0 -> 1.0
        prev_means = torch.cat([torch.ones((1,), dtype=torch.float32, device=self.device), level_means[:-1]], dim=0)
        prev_exists = torch.cat([torch.zeros((1,), dtype=torch.bool, device=self.device), has_level[:-1]], dim=0)
        gate_8 = torch.where(
            (~prev_exists) | (prev_means >= float(upstream_gate_threshold)),
            torch.ones((8,), dtype=torch.float32, device=self.device),
            torch.full((8,), 0.15, dtype=torch.float32, device=self.device),
        )
        rates = float(base_rate) * (gate_8 @ h_mask)
        pnn_next = (pnn + float(dt) * rates * act * (1.0 - pnn)).clamp(0.0, 1.0)
        self.pnn_maturity_fp16.copy_(pnn_next.to(torch.float16))
        return pnn_next

    def area_spec(self, area_idx_or_name: int | str) -> CorticalAreaSpec:
        if isinstance(area_idx_or_name, str):
            idx = AREA_INDEX_BY_NAME[area_idx_or_name]
        else:
            idx = int(area_idx_or_name)
        return CANONICAL_64_AREAS[idx]
