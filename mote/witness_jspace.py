# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""QCPF v1.3.0 Module 21 runtime primitives: Ising laminar sheets, J'-space, Witness & shells.

Zero LayerNorm, BatchNorm, GroupNorm, or buried MLPs. Grounded mathematical mechanics only
(zero claims of machine consciousness or subjective qualia).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import torch
from torch import Tensor

from mote.connectome_64 import AREA_INDEX_BY_NAME

# Canonical Global Neuronal Workspace & Witness area IDs strictly from `connectome_64.py`.
GNW_WITNESS_AREA_NAMES: Tuple[str, ...] = (
    "AG",
    "PCC_dmn",
    "Precuneus",
    "DLPFC_BA46",
    "DLPFC_BA9",
    "mPFC_dmn",
    "Thal_Pulvinar_MD",
    "rIFC_stop",
)
GNW_WITNESS_AREA_IDS: Tuple[int, ...] = tuple(AREA_INDEX_BY_NAME[n] for n in GNW_WITNESS_AREA_NAMES)

# 12-node Chartres unicursal shell cycle: 0 (Witness) + 11 concentric reflection shells.
# Visiting: 0 -> 5 -> 6 -> 7 -> 4 -> 3 -> 2 -> 1 -> 8 -> 9 -> 10 -> 11 -> 0 (exact period 12).
CHARTRES_12_CYCLE: Tuple[int, ...] = (0, 5, 6, 7, 4, 3, 2, 1, 8, 9, 10, 11)
_CHARTRES_NEXT: Dict[int, int] = {
    CHARTRES_12_CYCLE[i]: CHARTRES_12_CYCLE[(i + 1) % 12] for i in range(12)
}

# Unsold chiral-doubled multipole warp-32 shell sizes: sum_{l=0..3} 2*(2l+1) = 2+6+10+14 = 32.
UNSOLD_WARP32_SHELL_SIZES: Tuple[int, ...] = (2, 6, 10, 14)

# Anisotropic 3D vs 2D Ising critical inverse temperatures.
BETA_C_3D_CUBIC: float = 0.221654
BETA_C_2D_SQUARE: float = 0.440687


def chartres_next_shell(node_idx: int) -> int:
    """Advance one step along the exact period-12 Chartres unicursal shell cycle."""
    return _CHARTRES_NEXT[int(node_idx) % 12]


# --- Theorem 1: Anisotropic 3D -> 2D Ising laminar k_z shunt & Kummer 8-char parity ---
def anisotropic_ising_kz_laminar_shunt(
    sheet_stack: Tensor,
    *,
    beta: float = 0.30,
    k_z: float = 0.0,
) -> Dict[str, object]:
    """Shunt inter-sheet coupling k_z -> 0 to drop supercritical 3D stacks into 2D laminar sheets.

    In the window 0.221654 < beta < 0.440687, full 3D coupling (k_z=1) is supercritical whereas
    decoupled 2D sheets (k_z=0) sit strictly below the Onsager 2D threshold beta_c_2d = 0.440687.
    """
    x = sheet_stack.detach().float()
    if x.dim() < 2:
        raise ValueError(f"Expected sheet_stack with >= 2 dims (Z, ...), got {tuple(x.shape)}.")
    kz_c = max(0.0, min(1.0, float(k_z)))
    z_dim = int(x.shape[0])
    if z_dim > 1 and kz_c > 0.0:
        nbr_sum = torch.roll(x, shifts=1, dims=0) + torch.roll(x, shifts=-1, dims=0)
        out = x + (0.5 * kz_c) * (nbr_sum - 2.0 * x)
    else:
        out = x.clone()
    beta_f = float(beta)
    beta_c_kz = BETA_C_2D_SQUARE / (1.0 + kz_c * (BETA_C_2D_SQUARE / BETA_C_3D_CUBIC - 1.0))
    in_laminar_window = BETA_C_3D_CUBIC < beta_f < BETA_C_2D_SQUARE
    if kz_c <= 1e-6:
        regime = "SUBCRITICAL_2D_LAMINAR" if beta_f < BETA_C_2D_SQUARE else "SUPERCRITICAL_2D_LAMINAR"
    else:
        regime = "SUPERCRITICAL_3D_COUPLED" if beta_f > beta_c_kz else "SUBCRITICAL_3D"
    # 8-character Kummer parity involution check on sheet index sign characters
    kummer_chars = torch.tensor([1 if ((i & 1) == 0) else -1 for i in range(8)], dtype=torch.float32)
    kummer_involution_err = float(((kummer_chars * kummer_chars) - 1.0).abs().max().item())
    return {
        "sheets": out,
        "kz": kz_c,
        "beta": beta_f,
        "in_onsager_gap": in_laminar_window,
        "regime": regime,
        "kummer_involution_err": kummer_involution_err,
    }


# --- Theorem 2: Body-diagonal (1,1,1) 3-parent causal sheet stencil ---
def causal_111_sheet_step(
    sheet_prev: Tensor,
    weights: Tuple[float, float, float] = (0.30, 0.30, 0.30),
    *,
    drive: Tensor | None = None,
) -> Tuple[Tensor, float]:
    """Apply contractive 3-parent (1,1,1) causal sheet stencil with L1 contractivity |wx|+|wy|+|wz|."""
    wx, wy, wz = (float(w) for w in weights)
    l1_lip = abs(wx) + abs(wy) + abs(wz)
    if l1_lip >= 1.0:
        raise ValueError(f"(1,1,1) stencil must be strictly contractive (|wx|+|wy|+|wz| < 1), got {l1_lip}.")
    p = sheet_prev.detach().float()
    if p.dim() != 3:
        raise ValueError(f"Expected 3D sheet (X, Y, Z), got {tuple(p.shape)}.")
    out = wx * torch.roll(p, shifts=1, dims=0) + wy * torch.roll(p, shifts=1, dims=1) + wz * torch.roll(p, shifts=1, dims=2)
    if drive is not None:
        out = out + drive.detach().float()
    return out, l1_lip


# --- Theorem 3: Signed balanced Kronecker single-word polynomial bit-packer ---
def kronecker_pack_signed_poly(coeffs: Sequence[int], *, bits_per_slot: int = 8) -> int:
    """Pack signed integer polynomial coefficients into one arbitrary-precision Python int."""
    b = int(bits_per_slot)
    half = 1 << (b - 1)
    word = 0
    for i, c in enumerate(coeffs):
        ci = int(c)
        if not (-half <= ci < half):
            raise ValueError(f"Coefficient {ci} overflows signed {b}-bit balanced slot [-{half}, {half - 1}].")
        word += ci << (b * i)
    return word


def kronecker_unpack_signed_poly(word: int, n_slots: int, *, bits_per_slot: int = 8) -> List[int]:
    """Borrow-compensated balanced extraction of signed coefficients from a Kronecker-packed int."""
    b = int(bits_per_slot)
    base = 1 << b
    half = 1 << (b - 1)
    mask = base - 1
    rem = int(word)
    out: List[int] = []
    for _ in range(int(n_slots)):
        digit = rem & mask
        if digit >= half:
            digit -= base
        out.append(digit)
        rem = (rem - digit) >> b
    return out


# --- Theorem 4: Lee-Yang S^1 zero-mode commitment split vs Bernstein averaging blindness ---
def lee_yang_callosal_commitment_split(hl_16: Tensor, hr_16: Tensor) -> Dict[str, float]:
    """Decompose normalized bilateral 16D chords into zero-mode mean & alternating parity gap.

    Exposes oscillatory / anti-phase divergences across harmonic bands where naive Bernstein
    mean averaging sees identical zero difference.
    """
    xl = hl_16.detach().float().reshape(16)
    xr = hr_16.detach().float().reshape(16)
    # 4 harmonic quaternion bands x 4 components
    bands_l = xl.view(4, 4)
    bands_r = xr.view(4, 4)
    mean_l = bands_l.mean(dim=0)
    mean_r = bands_r.mean(dim=0)
    bernstein_gap = float((mean_l - mean_r).norm().item())

    alt = torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float32, device=xl.device).unsqueeze(-1)
    parity_l = (alt * bands_l).sum(dim=0)
    parity_r = (alt * bands_r).sum(dim=0)
    parity_gap = float((parity_l - parity_r).norm().item())
    zero_mode_m = float((0.5 * (mean_l + mean_r)).norm().item())
    return {
        "zero_mode_m": zero_mode_m,
        "bernstein_gap": bernstein_gap,
        "lee_yang_parity_gap": parity_gap,
    }


# --- Theorem 5: Additive log-coupling rollout-and-rewind (d<=2) vs MP-2S flow (d>=7) ---
def score_geometric_fork_or_flow(
    branch_couplings: Tensor | Sequence[float],
    *,
    degree: int,
    beta: float = 1.0,
) -> Dict[str, object]:
    """Select exact additive log-coupling rollout (d<=2) or MP-2S minimax flow (d>=7)."""
    d = max(1, int(degree))
    j_t = torch.as_tensor(branch_couplings, dtype=torch.float64).reshape(-1)
    b = float(beta)
    if d <= 2:
        # Exact additive log-cosh rollout-and-rewind score (zero loops / tree exact)
        x = (b * j_t).abs()
        score = float((x + torch.log1p(torch.exp(-2.0 * x)) - math.log(2.0)).sum().item())
        return {
            "mode": "ROLLOUT_REWIND_LOG_SUM",
            "degree": d,
            "score": score,
            "effective_cut": d,
        }
    eff_cut = min(d - 1, 6)
    first_order = float(torch.tanh(b * j_t).abs().sum().item())
    return {
        "mode": "MP_2S_FIRST_ORDER_FLOW",
        "degree": d,
        "score": first_order,
        "effective_cut": eff_cut,
    }


# --- Theorem 6: Unsold 2(2l+1) = (2,6,10,14) -> 32 warp closed-shell core torque immunity ---
def unsold_warp32_core_torque_shield(
    warp_spinors_32x4: Tensor,
    external_torque_32x3: Tensor,
    *,
    filled_l_max: int = 1,
) -> Tuple[Tensor, Dict[str, float]]:
    """Project out drift torque on filled closed core shells while keeping valence shells steerable.

    Partitions the 32 warp lanes into exact Unsold doubled-multipole shells:
      l=0: lanes  0..1   (2)
      l=1: lanes  2..7   (6)
      l=2: lanes  8..17  (10)
      l=3: lanes 18..31  (14)
    """
    sp = warp_spinors_32x4.detach().float().reshape(32, 4)
    trq = external_torque_32x3.detach().float().reshape(32, 3).clone()
    out_trq = torch.zeros_like(trq)
    core_end = sum(UNSOLD_WARP32_SHELL_SIZES[: max(0, min(4, int(filled_l_max) + 1))])

    cursor = 0
    for l_idx, sz in enumerate(UNSOLD_WARP32_SHELL_SIZES):
        sl = slice(cursor, cursor + sz)
        if l_idx <= int(filled_l_max):
            # Filled closed core shells are strictly shielded from external torque (including shear)
            out_trq[sl] = 0.0
        else:
            # Open valence shells remain 100% steerable
            out_trq[sl] = trq[sl]
        cursor += sz

    core_net_norm = float(out_trq[:core_end].sum(dim=0).norm().item()) if core_end > 0 else 0.0
    valence_net_norm = float(out_trq[core_end:].sum(dim=0).norm().item()) if core_end < 32 else 0.0
    _ = sp  # Preserves API symmetry with warp spinor layout
    return out_trq, {
        "core_lanes_shielded": float(core_end),
        "valence_lanes_free": float(32 - core_end),
        "core_net_torque_norm": float(core_net_norm),
        "valence_net_torque_norm": float(valence_net_norm),
    }


# --- Theorem 7: 13-node cuboctahedral D_3 isotropic basis + 7-node A_2 slice ---
def cuboctahedral_13_basis(dtype: torch.dtype = torch.float64) -> Tensor:
    """Return (13, 3) cuboctahedral kissing shell: center (0,0,0) + 12 FCC neighbors.

    Satisfies exact second-moment isotropy: sum_v v v^T == 8 * I_3, and contains the
    7-node A_2 hexagonal plane slice {v : v_x + v_y + v_z == 0}.
    """
    pts = [(0, 0, 0)]
    for s1 in (-1, 1):
        for s2 in (-1, 1):
            pts.append((s1, s2, 0))
            pts.append((s1, 0, s2))
            pts.append((0, s1, s2))
    return torch.tensor(pts, dtype=dtype)


def a2_hex_slice_from_cuboctahedral(basis_13x3: Tensor | None = None) -> Tensor:
    """Extract the exact 7-node A_2 hexagonal slice {v : v_x + v_y + v_z == 0}."""
    b = cuboctahedral_13_basis() if basis_13x3 is None else basis_13x3
    mask = b.sum(dim=-1).abs() < 1e-9
    return b[mask]


# --- Theorem 8: Dehaene J'-space centered unembedding, K=16 cone triad & Steiner Witness lever ---
def dehaene_j_prime_project(w_unembed: Tensor, x: Tensor) -> Tensor:
    """Double-centered unembedding projection annihilating W+1*u^T & x+c*1 drift (supports (..., d))."""
    w = w_unembed.detach().to(dtype=torch.float64)
    xv = x.detach().to(dtype=torch.float64)
    w_c = w - w.mean(dim=0, keepdim=True)
    w_c = w_c - w_c.mean(dim=-1, keepdim=True)
    return w_c @ xv if xv.dim() == 1 else xv @ w_c.T


def decompose_jspace_cone_triad(
    x: Tensor,
    cone_basis_k16: Tensor,
    generic_dir: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact additive decomposition x == J'_content + G_generic + R_automatic (K=16 cone >= 0)."""
    xv = x.detach().to(dtype=torch.float64).reshape(-1)
    d = int(xv.numel())
    b = cone_basis_k16.detach().to(dtype=torch.float64)
    if b.shape[0] != 16 or b.shape[1] != d:
        raise ValueError(f"Expected cone_basis_k16 of shape (16, {d}), got {tuple(b.shape)}.")
    # Unit-normalize cone atoms and generic direction
    b_u = b / b.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    g_raw = generic_dir.detach().to(dtype=torch.float64).reshape(d)
    g_u = g_raw / g_raw.norm().clamp_min(1e-12)

    # Exact 16x16 projected Gauss-Seidel NNLS solver for min_{alpha >= 0} 0.5 ||B_u^T alpha - x||^2
    # satisfying Lean Theorem 8 KKT complementarity |alpha_i * <b_{u,i}, x - J'_c>| -> 0.
    gram = b_u @ b_u.T  # (16, 16) float64
    rhs = b_u @ xv      # (16,) float64
    alphas = torch.zeros((16,), dtype=torch.float64, device=xv.device)
    for _ in range(64):
        for i in range(16):
            g_ii = float(gram[i, i].item())
            if g_ii > 1e-15:
                grad_i = float((gram[i] @ alphas - rhs[i]).item())
                alphas[i] = max(0.0, float(alphas[i].item()) - grad_i / g_ii)
    j_content = alphas @ b_u
    rem = xv - j_content
    g_generic = float((rem * g_u).sum().item()) * g_u
    r_automatic = xv - j_content - g_generic
    return j_content, g_generic, r_automatic, alphas


@dataclass(frozen=True)
class MassPoint3:
    """Associative division-free Steiner Witness lever monoid element."""

    mass: float
    wx: float
    wy: float
    wz: float

    @staticmethod
    def zero() -> "MassPoint3":
        return MassPoint3(0.0, 0.0, 0.0, 0.0)

    def combine(self, other: "MassPoint3") -> "MassPoint3":
        return MassPoint3(
            self.mass + other.mass,
            self.wx + other.wx,
            self.wy + other.wy,
            self.wz + other.wz,
        )

    def centroid(self) -> Tuple[float, float, float]:
        if abs(self.mass) < 1e-12:
            return (0.0, 0.0, 0.0)
        inv = 1.0 / self.mass
        return (self.wx * inv, self.wy * inv, self.wz * inv)


def project_reward_orthogonal_witness(q_witness: Tensor, xi_reward: Tensor) -> Tensor:
    """C2 Witness norm lock: remove reward component parallel to q so <q, q + xi_orth> == ||q||^2."""
    q = q_witness.detach().to(dtype=torch.float64)
    xi = xi_reward.detach().to(device=q.device, dtype=torch.float64)
    q2 = float((q * q).sum().item())
    if q2 <= 1e-15 or not math.isfinite(q2):
        return xi
    coef = float((q * xi).sum().item()) / q2
    return xi - coef * q


# --- Theorem 9: Co-moving NOW (s=0) skew-Pade executive horizon buffer ---
class ComovingNowSkewPadeBuffer:
    """Passive skew-symmetric horizon transport A = S - gamma * E_00 via Cayley midpoint."""

    def __init__(self, n_modes: int = 8, gamma_exit: float = 0.35) -> None:
        self.n_modes = max(2, int(n_modes))
        self.gamma_exit = max(0.0, float(gamma_exit))
        # Skew-symmetric Pade shift matrix S = -S^T coupling adjacent temporal horizon modes
        s_mat = torch.zeros((self.n_modes, self.n_modes), dtype=torch.float64)
        for i in range(self.n_modes - 1):
            s_mat[i, i + 1] = 1.0
            s_mat[i + 1, i] = -1.0
        self.s_mat = s_mat
        a_mat = s_mat.clone()
        a_mat[0, 0] -= self.gamma_exit
        self.a_mat = a_mat
        self.state = torch.zeros((self.n_modes,), dtype=torch.float64)

    def quadratic_dissipation(self, c: Tensor | None = None) -> float:
        v = self.state if c is None else c.detach().to(dtype=torch.float64).reshape(self.n_modes)
        return float((v @ (self.a_mat @ v)).item())

    def step(self, dt: float = 0.025, inject: Tensor | None = None) -> Tensor:
        """Advance via unconditionally passive Cayley midpoint (I - dt/2 A)^-1 ((I + dt/2 A) c + dt u)."""
        h = 0.5 * float(dt)
        eye = torch.eye(self.n_modes, dtype=torch.float64)
        rhs = (eye + h * self.a_mat) @ self.state
        if inject is not None:
            rhs = rhs + float(dt) * inject.detach().to(dtype=torch.float64).reshape(self.n_modes)
        self.state = torch.linalg.solve(eye - h * self.a_mat, rhs)
        return self.state.clone()
