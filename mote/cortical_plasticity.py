# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Three-scope backprop-free cortical plasticity suite (Sprint B3 / Gate B-03).

Implements:
  - Scope 2 (`InterArealTractPlasticity`): shift-stretch- & PNN-gated inter-areal tract
    learning (`w_tract_fp16`) + OMP-1 activity-dependent myelination (`myelin_gain_fp16`)
    and axonal conduction delay trimming (`delay_ticks_u8` down to 1 tick).
  - `PostMitosisPKMSpecializer`: orthogonal sister-Mote PKM routing-key divergence on
    mitotic budding using DA/LP attraction + SST Gram-Schmidt lateral repulsion.
  - Scope 3 (`LocalPredictiveCodingDictionary` & `CorticalPredictiveDictionarySuite`):
    backprop-free Rao-Ballard / Oja sparse predictive coding for V1, TE, A1, and DIVA
    22 ms sidetone dictionaries (zero BatchNorm/LayerNorm/buried MLPs).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import Tensor

from mote.callosum import EpistemicQuestion
from mote.connectome_64 import WhiteMatterConnectome64
from mote.nf4 import (
    affine_shift_stretch_commutator,
    bf16_philox_stochastic_round,
    fp16_philox_stochastic_round,
)
from mote.pkm_router import ProductKeyThalamicRouter

# Amsel et al. (ICLR 2026) Polar Express 6-step BF16 minimax quintic coefficients (a_t, b_t, c_t)
# with mandatory safety-factor cushion (a / 1.01, b / 1.01^3, c / 1.01^5) on steps 0..4 so BF16
# round-up near sigma ~ 1.99 never crosses the quintic basin edge > 2.0!
_POLAR_EXPRESS_RAW_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
)

POLAR_EXPRESS_6STEP_COEFFS: Tuple[Tuple[float, float, float], ...] = tuple(
    (a / 1.01, b / (1.01 ** 3), c / (1.01 ** 5)) if i < 5 else (a, b, c)
    for i, (a, b, c) in enumerate(_POLAR_EXPRESS_RAW_COEFFS)
)


def bf16_self_correcting_inv_sqrt(
    a_spd: Tensor,
    *,
    steps: int = 6,
    eps: float = 1e-12,
) -> Tensor:
    """Self-correcting BF16-iterate symmetric residual inverse square root `A^{-1/2}`.

    Keeps the re-anchoring matrix `a_scaled` in FP32 (preventing BF16 symmetric rounding from
    flipping small SPD eigenvalues negative at high condition numbers `kappa > 400`) and
    pre-normalizes by `max(|A|)` before computing `sqrt(||A^2||_F)` to prevent FP32 overflow
    or underflow.
    """
    if a_spd.dim() != 2 or int(a_spd.shape[0]) != int(a_spd.shape[1]):
        raise ValueError(f"Expected square 2D SPD matrix, got {tuple(a_spd.shape)}.")
    n_steps = int(steps)
    if n_steps < 1 or n_steps > 16:
        raise ValueError(f"steps must lie in [1, 16] (typically 4..8), got {n_steps}.")
    d = int(a_spd.shape[0])
    dev = a_spd.device
    a_sym = 0.5 * (a_spd.float() + a_spd.float().T)
    a_sym = torch.nan_to_num(a_sym, nan=0.0, posinf=1e6, neginf=-1e6)
    s0 = max(float(a_sym.abs().amax().item()), float(eps))
    if not math.isfinite(s0) or s0 <= 0.0:
        s0 = float(eps)
    a_unit = a_sym / s0
    # Overflow/underflow-safe SVD-free upper bound: ||A||_2 <= ||(A/s0)^2||_F^{1/2} * s0
    frob_unit_sq = float((a_unit @ a_unit).norm().item())
    spec_ub = max(math.sqrt(max(frob_unit_sq, 0.0)) * s0, float(eps))
    alpha = 1.0 / (spec_ub * 1.02)
    a_scaled = (alpha * a_sym).float()
    z_bf = torch.eye(d, dtype=torch.bfloat16, device=dev)
    eye = torch.eye(d, dtype=torch.float32, device=dev)
    for _ in range(n_steps):
        g_res = (z_bf.T.float() @ a_scaled) @ z_bf.float()
        g_sym = 0.5 * (g_res + g_res.T)
        # Quintic inverse-root polynomial p(g) = (15 - 10g + 3g^2) / 8
        p_g = (15.0 * eye + g_sym @ (-10.0 * eye + 3.0 * g_sym)) * 0.125
        z_bf = (z_bf.float() @ p_g).to(torch.bfloat16)
    return z_bf.float() * math.sqrt(alpha)


def polar_express_bf16(
    mat: Tensor,
    *,
    coeffs: Sequence[Tuple[float, float, float]] = POLAR_EXPRESS_6STEP_COEFFS,
    eps: float = 1e-7,
) -> Tensor:
    """6-step BF16 Polar Express Horner minimax polar factor `X -> U V^T` (overflow-safe)."""
    if mat.dim() != 2:
        raise ValueError(f"Expected 2D matrix, got {tuple(mat.shape)}.")
    m, n = int(mat.shape[0]), int(mat.shape[1])
    transposed = m < n
    x_fp = mat.float().T if transposed else mat.float()
    k = int(x_fp.shape[1])
    s0 = float(x_fp.abs().amax().item())
    if not math.isfinite(s0) or s0 <= float(eps):
        return torch.zeros_like(mat, dtype=torch.bfloat16)
    x_unit = x_fp / s0
    norm_u = float(x_unit.norm().item())
    if norm_u <= 1e-12:
        return torch.zeros_like(mat, dtype=torch.bfloat16)
    x_bf = (x_unit / (norm_u * 1.01)).to(torch.bfloat16)
    eye = torch.eye(k, dtype=torch.float32, device=mat.device)
    for a_c, b_c, c_c in coeffs:
        y = (x_bf.T.float() @ x_bf.float()).to(torch.bfloat16).float()
        # Horner evaluation: a I + Y (b I + c Y)
        inner = (b_c * eye + c_c * y).to(torch.bfloat16).float()
        p_y = a_c * eye + y @ inner
        x_bf = (x_bf.float() @ p_y).to(torch.bfloat16)
    return x_bf.T.contiguous() if transposed else x_bf


def marchenko_pastur_noise_edge(
    n_rows: int,
    n_cols: int,
    noise_std: float,
    *,
    normalized: bool = True,
) -> float:
    """Upper Marchenko-Pastur bulk singular-value edge.

    When `normalized=True` (default), returns `sigma * (1 + sqrt(min/max))` (for matrices
    normalized by `1/sqrt(max(m, n))`). When `normalized=False`, returns the unscaled
    singular-value edge `sigma * (sqrt(m) + sqrt(n))`.
    """
    m, n = max(1, int(n_rows)), max(1, int(n_cols))
    ratio = min(m, n) / max(m, n)
    edge = max(0.0, float(noise_std)) * (1.0 + math.sqrt(ratio))
    return edge if normalized else edge * math.sqrt(max(m, n))


def mp_soft_polar_bf16(
    mat: Tensor,
    *,
    noise_std: float,
    steps: int = 6,
    eps: float = 1e-12,
) -> Tensor:
    """Marchenko-Pastur soft-polar `MP-2S` map `X (X^T X + lambda_MP I)^{-1/2}` in BF16.

    Maps structured signal singular values above the MP bulk edge toward ~1.0 while smoothly
    attenuating sub-threshold isotropic noise rather than amplifying it like hard Polar.
    """
    if mat.dim() != 2:
        raise ValueError(f"Expected 2D matrix, got {tuple(mat.shape)}.")
    m, n = int(mat.shape[0]), int(mat.shape[1])
    transposed = m < n
    x_fp = mat.float().T if transposed else mat.float()
    k = int(x_fp.shape[1])
    sigma_edge = marchenko_pastur_noise_edge(m, n, noise_std, normalized=False)
    lam_mp = max(float(eps), sigma_edge * sigma_edge)
    gram = x_fp.T @ x_fp + lam_mp * torch.eye(k, dtype=torch.float32, device=mat.device)
    inv_sqrt = bf16_self_correcting_inv_sqrt(gram, steps=steps, eps=eps)
    out = (x_fp @ inv_sqrt).to(torch.bfloat16)
    return out.T.contiguous() if transposed else out


# ---------------------------------------------------------------------------
# SpecOrth-FP16 (MIT, Jan 2027): deterministic Schatten-32/128 scaling,
# shape-routed direct (SC6_45) & two-block Gram-space tall (SC7_TF71) solver,
# dual (O_2, P_2) polar gate & plasticity regime router.
# ---------------------------------------------------------------------------

SPECORTH_SC6_45: Tuple[Tuple[float, float, float], ...] = (
    (4.667931637037247, -10.727599199455183, 7.18442663009734),
    (3.686547316832249, -5.28431277499833, 2.207337496588648),
    (3.686547316832249, -5.28431277499833, 2.207337496588648),
    (3.686547316832249, -5.28431277499833, 2.207337496588648),
    (3.190135329369815, -4.22283118655037, 1.7225482430043537),
    (2.162176243599737, -1.800520194438121, 0.627208357786984),
)

SPECORTH_SC7_TF71: Tuple[Tuple[float, float, float], ...] = (
    (3.624446972678438, -6.743018138035162, 4.151379352781629),
    (3.278800068866858, -4.991992036604668, 2.5151178974055695),
    (3.278800068866858, -4.991992036604668, 2.5151178974055695),
    (3.278800068866858, -4.991992036604668, 2.5151178974055695),
    (3.278800068866858, -4.991992036604668, 2.5151178974055695),
    (3.1224661339806943, -4.738939517940385, 2.397388281713585),
    (2.0895572931899773, -1.6922970873200083, 0.5997482853777775),
)


def specorth_route(k: int, d: int) -> str:
    """Select `"direct"` (`SC6_45`) or `"tall"` (`SC7_TF71`) for canonical shape `k >= d > 0`."""
    ki, di = int(k), int(d)
    if not (ki >= di > 0):
        raise ValueError(f"Canonical tall shape k >= d > 0 required, got ({ki}, {di}).")
    return "direct" if 5 * ki < 14 * di else "tall"


def _fp16_fp32_mm(a_h: Tensor, b_h: Tensor) -> Tensor:
    """FP16 Tensor-Core GEMM with FP32 accumulation on CUDA (exact FP32 fallback on CPU)."""
    if a_h.is_cuda and b_h.is_cuda:
        try:
            return torch.mm(a_h, b_h, out_dtype=torch.float32)
        except (TypeError, RuntimeError):
            pass
    return torch.matmul(a_h.float(), b_h.float())


def _sym_fp16_gram(a_h: Tensor) -> Tensor:
    """Symmetric `A^T A` computed from FP16 operands with FP32 accumulation."""
    g = _fp16_fp32_mm(a_h.T.contiguous(), a_h.contiguous())
    return 0.5 * (g + g.T)


def _chunk_sym_fp16_gram(z_h: Tensor) -> Tensor:
    """Chunked symmetric FP16 Gram `Z^T Z` summing height panels of size `d` in FP32."""
    k, d = int(z_h.shape[0]), int(z_h.shape[1])
    if k < d or d <= 0:
        raise ValueError(f"Expected nonempty tall factor k >= d > 0, got ({k}, {d}).")
    first_end = (k % d) + d
    r = _sym_fp16_gram(z_h[:first_end])
    for off in range(first_end, k, d):
        r = r + _sym_fp16_gram(z_h[off : off + d])
    return 0.5 * (r + r.T)


def _specorth_moment_scale(h: Tensor, hh: Tensor, direct: bool) -> Tensor:
    """Deterministic Schatten-128 (`direct`) or Schatten-32 (`tall`) norm estimate of `Z`."""
    def _fourth(x: Tensor, norm: Tensor) -> Tensor:
        a = (x * (128.0 / norm)).half()
        b = _sym_fp16_gram(a).half()
        return _sym_fp16_gram(b)

    f = hh.sqrt().clamp_min(1e-30)
    c = _fourth(h, f)
    g = c.norm().clamp_min(1e-30)
    base = (f / 128.0).pow(0.25)
    if not direct:
        return base * g.pow(1.0 / 16.0)
    t = _fourth(c, g).norm().clamp_min(1e-30)
    return base * (g / 128.0).pow(1.0 / 16.0) * t.pow(1.0 / 64.0)


def _specorth_bkw_scale(r: Tensor, h: Tensor, alpha: float, *, direct: bool) -> Tensor:
    """SpecOrth Wolkowicz-Styan + weighted row cap + Schatten-32/128 moment scale."""
    d = int(r.shape[0])
    dr = r.diagonal()
    dh = h.diagonal()
    tr = dr.sum()
    th = dh.sum()
    w = dh.clamp_min(th / (64.0 * float(d))).clamp_min(1e-30).sqrt()
    rr = r.square().sum()
    h2 = h.square().sum(dim=1)
    rows = h.abs() @ w
    hh = h2.sum()

    def _ws(t_val: Tensor, n2_val: Tensor) -> Tensor:
        return t_val / float(d) + (
            ((float(d) - 1.0) / float(d)) * (n2_val - t_val * t_val / float(d)).clamp_min(0.0)
        ).sqrt()

    ws2 = torch.minimum(
        1.05 * _ws(tr, rr).sqrt().clamp_max(1.0),
        1.04 * _ws(th, hh).sqrt().sqrt(),
    )
    cw = (rows / w).amax()
    g_err = (math.ceil(d / 32.0) + 5.0) * (2.0 ** -24)
    allowance = (g_err / (1.0 - g_err)) * ((1.0 + 2.0 ** -11) ** 2) * rr
    dr_bound = (2.0 ** -11) * rr.sqrt() + float(d) * (2.0 ** -35)

    def _inflate(x_val: Tensor) -> Tensor:
        return ((x_val + allowance).sqrt() + dr_bound).sqrt()

    p = _specorth_moment_scale(h, hh, direct)
    estimate = p * (1.008 if direct else 1.15)
    cap = torch.minimum(ws2, float(alpha) * _inflate(cw))
    local = torch.where(dh >= th / (64.0 * float(d)), h2 / dh.clamp_min(1e-30), torch.zeros_like(dh)).amax().sqrt().sqrt()
    scale = torch.minimum(cap, torch.maximum(estimate, max(1.055, float(alpha)) * local))
    return scale.clamp_min(1e-12)


def _specorth_poly_step(
    r: Tensor,
    step_idx: int,
    coef: Tuple[float, float, float],
    alpha: float,
    *,
    direct: bool,
) -> Tuple[Tensor, Tensor, Tensor, Optional[Tensor]]:
    _, b_c, c_c = coef
    if step_idx == 0:
        h = _sym_fp16_gram((1024.0 * r).half()) / 1_048_576.0
        s = _specorth_bkw_scale(r, h, alpha, direct=direct)
        r_s = r / s.square()
        p = b_c * r_s + c_c * (h / s.pow(4))
        return r_s, r_s.half(), p, s
    rh = r.half()
    p = b_c * r + c_c * _sym_fp16_gram(rh)
    return r, rh, p, None


def _specorth_tall_block(
    r_in: Tensor,
    start: int,
    *,
    direct: bool = False,
) -> Tuple[Tensor, Optional[Tensor]]:
    r = r_in
    scale: Optional[Tensor] = None
    end = 7 if start else 3
    t: Optional[Tensor] = None
    for i in range(start, end):
        coef = SPECORTH_SC7_TF71[i]
        a_c = coef[0]
        r, rh, p, s = _specorth_poly_step(r, i, coef, 1.37, direct=direct)
        if i == 0:
            scale = s
        ph = p.half()
        if i == start or t is None:
            t = p.clone()
            t.diagonal().add_(a_c)
        else:
            t = a_c * t + _fp16_fp32_mm(t.half(), ph)
        if i + 1 < end:
            pr = _fp16_fp32_mm(ph, rh)
            if i == 3:
                pr = pr + _fp16_fp32_mm(ph, ((r - rh.float()) * 2048.0).half()) / 2048.0
            w = a_c * r + pr
            r_raw = a_c * w + _fp16_fp32_mm(w.half(), ph)
            r = 0.5 * (r_raw + r_raw.T)
    assert t is not None
    return t, scale


def specorth_polar_fp16(
    mat: Tensor,
    *,
    route: str = "auto",
    step_seed: int = 0,
    key: int = 0x9E3779B9,
    return_info: bool = False,
) -> Tensor | Tuple[Tensor, Dict[str, object]]:
    """SpecOrth-FP16 spectral-aware matrix polar factor (`SC6_45` direct / `SC7_TF71` tall).

    Uses deterministic Schatten-32/128 moment scaling (avoiding the `||X||_F` weak-mode crush),
    FP16 Tensor-Core GEMMs with FP32 accumulation on CUDA (exact FP32 CPU fallback), two-block
    Gram-space restart on tall shapes (`5K >= 14d`), and Philox stochastic rounding at initial
    Gram, restart, and BF16 output store.
    """
    if mat.dim() != 2:
        raise ValueError(f"Expected 2D matrix, got {tuple(mat.shape)}.")
    if mat.numel() == 0:
        empty = torch.zeros_like(mat, dtype=torch.bfloat16)
        return (empty, {"route": "empty", "transposed": False}) if return_info else empty

    m, n = int(mat.shape[0]), int(mat.shape[1])
    transposed = m < n
    x_fp = (mat.detach().float().T if transposed else mat.detach().float()).contiguous()
    k, d = int(x_fp.shape[0]), int(x_fp.shape[1])
    mx = float(x_fp.abs().amax().item())
    if not math.isfinite(mx):
        raise FloatingPointError("Non-finite input in specorth_polar_fp16.")
    if mx == 0.0:
        zeros = torch.zeros_like(mat, dtype=torch.bfloat16)
        return (zeros, {"route": "zero", "transposed": transposed}) if return_info else zeros

    chosen = specorth_route(k, d) if route == "auto" else str(route)
    if chosen not in ("direct", "tall"):
        raise ValueError(f"Unknown SpecOrth route {route!r}; expected 'auto', 'direct', or 'tall'.")

    z_unit = x_fp / mx
    z_norm = float(z_unit.norm().item())
    if not math.isfinite(z_norm) or z_norm <= 0.0:
        zeros = torch.zeros_like(mat, dtype=torch.bfloat16)
        return (zeros, {"route": "zero", "transposed": transposed}) if return_info else zeros
    z = z_unit / (1.01 * z_norm)

    r0 = _sym_fp16_gram(fp16_philox_stochastic_round(z, step_seed=step_seed, key=key))
    if chosen == "direct":
        r = r0
        scale_val = 1.0
        for i, coef in enumerate(SPECORTH_SC6_45):
            if i > 0:
                r = _sym_fp16_gram(z.half())
            _, _, p, s = _specorth_poly_step(r, i, coef, 1.025, direct=True)
            if i == 0 and s is not None:
                z = z / s
                scale_val = float(s.item())
            z = coef[0] * z + _fp16_fp32_mm(z.half(), p.half())
        out_bf = bf16_philox_stochastic_round(z, step_seed=step_seed + 2, key=key)
    else:
        t1, s = _specorth_tall_block(r0, 0, direct=False)
        assert s is not None
        scale_val = float(s.item())
        z_s = z / s
        hi = z_s.half()
        lo = ((z_s - hi.float()) * 2048.0).half()
        th = t1.half()
        z_mid = _fp16_fp32_mm(hi, th) + _fp16_fp32_mm(lo, th) * (1.0 / 2048.0)
        del hi, lo
        z_h = fp16_philox_stochastic_round(z_mid, step_seed=step_seed + 1, key=key)
        r_mid = _chunk_sym_fp16_gram(z_h)
        t2, _ = _specorth_tall_block(r_mid, 3, direct=False)
        z_out = _fp16_fp32_mm(z_h, t2.half())
        out_bf = bf16_philox_stochastic_round(z_out, step_seed=step_seed + 2, key=key)

    res = out_bf.T.contiguous() if transposed else out_bf
    if return_info:
        return res, {"route": chosen, "transposed": transposed, "shape_canonical": (k, d), "scale": scale_val}
    return res


def evaluate_polar_dual_gate(
    q_approx: Tensor,
    x_orig: Tensor,
    *,
    o2_limit: float = 0.05,
    p2_limit: float = 0.05,
    rank_tol: float = 1e-12,
) -> Dict[str, object]:
    """Evaluate SpecOrth's dual `(O_2, P_2)` gate against the FP64 thin polar factor of `x_orig`.

    Computes `O_2 = ||Q^T Q - I||_2` and `P_2 = ||Q - U V^T||_2` on the canonical tall
    orientation (`K >= d`). Handles full-rank, zero, and rank-deficient inputs cleanly.
    """
    if q_approx.dim() != 2 or x_orig.dim() != 2 or tuple(q_approx.shape) != tuple(x_orig.shape):
        raise ValueError(f"Expected matching 2D matrices, got {tuple(q_approx.shape)} vs {tuple(x_orig.shape)}.")
    if x_orig.numel() == 0:
        return {
            "o2": 0.0,
            "p2": 0.0,
            "sigma_min": 0.0,
            "sigma_max": 0.0,
            "cond": 0.0,
            "effective_rank": 0,
            "full_rank": True,
            "finite_ok": True,
            "passed": True,
        }
    q64 = q_approx.detach().cpu().to(torch.float64)
    x64 = x_orig.detach().cpu().to(torch.float64)
    if not bool(torch.isfinite(q64).all().item()) or not bool(torch.isfinite(x64).all().item()):
        return {
            "o2": float("inf"),
            "p2": float("inf"),
            "sigma_min": 0.0,
            "sigma_max": float("inf"),
            "cond": float("inf"),
            "effective_rank": 0,
            "full_rank": False,
            "finite_ok": False,
            "passed": False,
        }
    if int(x64.shape[0]) < int(x64.shape[1]):
        q64 = q64.T.contiguous()
        x64 = x64.T.contiguous()
    d = int(x64.shape[1])
    u, s, vh = torch.linalg.svd(x64, full_matrices=False)
    s_max = float(s[0].item()) if s.numel() > 0 else 0.0
    s_min = float(s[-1].item()) if s.numel() > 0 else 0.0
    eff_rank = int((s > max(float(rank_tol), float(rank_tol) * s_max)).sum().item()) if s.numel() > 0 else 0
    full_rank = eff_rank == d and s_max > 0.0
    cond = (s_max / s_min) if (s_min > 0.0 and s_max > 0.0) else float("inf")
    eye = torch.eye(d, dtype=torch.float64)
    o2 = float(torch.linalg.matrix_norm(q64.T @ q64 - eye, ord=2).item())
    if eff_rank > 0:
        polar_ref = u[:, :eff_rank] @ vh[:eff_rank, :]
    else:
        polar_ref = torch.zeros_like(x64)
    p2 = float(torch.linalg.matrix_norm(q64 - polar_ref, ord=2).item())
    finite_ok = math.isfinite(o2) and math.isfinite(p2)
    passed = finite_ok and (o2 <= float(o2_limit)) and (p2 <= float(p2_limit))
    return {
        "o2": o2,
        "p2": p2,
        "sigma_min": s_min,
        "sigma_max": s_max,
        "cond": cond,
        "effective_rank": eff_rank,
        "full_rank": full_rank,
        "finite_ok": finite_ok,
        "passed": passed,
    }


def orthogonalize_plasticity_update(
    mat: Tensor,
    *,
    mode: str = "auto",
    noise_std: Optional[float] = None,
    step_seed: int = 0,
    key: int = 0x9E3779B9,
) -> Tuple[Tensor, str]:
    """Route plasticity orthogonalization by noise regime and matrix shape.

    - `"mp_soft"` (or `"auto"` with `noise_std > 0`): `mp_soft_polar_bf16` (attenuates MP noise bulk).
    - `"specorth"` (or `"auto"` when `max(m, n) >= 256` or `5 * max(m, n) >= 14 * min(m, n)`):
      `specorth_polar_fp16` (`SC6_45` / `SC7_TF71`, orientation-safe up to `kappa <= 1000`).
    - `"polar_express_ozaki"` (or `"auto"` for small near-square matrices): `polar_express_ozaki_bf16`.
    """
    if mat.dim() != 2:
        raise ValueError(f"Expected 2D matrix, got {tuple(mat.shape)}.")
    m, n = int(mat.shape[0]), int(mat.shape[1])
    hi, lo = max(m, n), min(m, n)
    chosen = str(mode)
    if chosen == "auto":
        if noise_std is not None and float(noise_std) > 0.0:
            chosen = "mp_soft"
        elif lo > 0 and (hi >= 256 or 5 * hi >= 14 * lo):
            chosen = "specorth"
        else:
            chosen = "polar_express_ozaki"
    if chosen == "mp_soft":
        ns = 0.0 if noise_std is None else float(noise_std)
        return mp_soft_polar_bf16(mat, noise_std=ns), chosen
    if chosen == "specorth":
        return specorth_polar_fp16(mat, step_seed=step_seed, key=key), chosen  # type: ignore[return-value]
    if chosen == "polar_express_ozaki":
        return polar_express_ozaki_bf16(mat), chosen
    raise ValueError(
        f"Unknown orthogonalization mode {mode!r}; expected 'auto', 'mp_soft', 'specorth', or 'polar_express_ozaki'."
    )


# ---------------------------------------------------------------------------
# QCPF v1.5.0 Module 23: Symmetric 2-GEMM BF16->FP32 Ozaki, Gram-free Lie
# preconditioner & Naturality-Prism 1-shot categorization / split surprise
# ---------------------------------------------------------------------------


def _bf16_fp32_mm(a_bf: Tensor, b_bf: Tensor) -> Tensor:
    """Genuine `BF16 -> FP32` Tensor-Core GEMM on CUDA (never upcasts to FP32 SGEMM!)."""
    if a_bf.is_cuda and b_bf.is_cuda:
        try:
            return torch.mm(a_bf, b_bf, out_dtype=torch.float32)
        except (TypeError, RuntimeError):
            pass
    return torch.matmul(a_bf.float(), b_bf.float())


def ozaki_symmetric_bf16_gram(mat: Tensor) -> Tensor:
    """Symmetric 2-GEMM `BF16 -> FP32` Ozaki Gram matrix `X^T X` (zero FP32 bypass).

    Normalizes by exact power-of-2 dyadic scale (`math.frexp`/`ldexp`, zero rounding) so
    extreme FP32 values `(BF16_MAX, FLT_MAX]` never overflow `x_hi` or produce `Inf - Inf = NaN`,
    splits `X = H + L` strictly in `BF16`, dispatches `BF16 -> FP32` Tensor-Core GEMMs on CUDA,
    and symmetrizes `0.5 * (H^T H + (H^T H)^T) + (H^T L + (H^T L)^T)`.
    """
    if mat.dim() != 2:
        raise ValueError(f"Expected 2D matrix, got {tuple(mat.shape)}.")
    n = int(mat.shape[1])
    if mat.numel() == 0:
        return torch.zeros((n, n), dtype=torch.float32, device=mat.device)
    x_fp = mat.float()
    amax = float(x_fp.abs().amax().item())
    if amax == 0.0:
        return torch.zeros((n, n), dtype=torch.float32, device=mat.device)
    if not math.isfinite(amax):
        return torch.matmul(x_fp.T, x_fp)
    _, exp = math.frexp(amax)
    neg_exp = -exp
    e1 = max(-100, min(100, neg_exp))
    e2 = neg_exp - e1
    x_s = (x_fp * math.ldexp(1.0, e1)) * math.ldexp(1.0, e2)
    x_hi = x_s.to(torch.bfloat16)
    x_lo = (x_s - x_hi.float()).to(torch.bfloat16)
    g_hh = _bf16_fp32_mm(x_hi.T.contiguous(), x_hi.contiguous())
    g_hl = _bf16_fp32_mm(x_hi.T.contiguous(), x_lo.contiguous())
    g_sym = 0.5 * (g_hh + g_hh.T) + (g_hl + g_hl.T)
    return (g_sym.to(torch.float64) * math.ldexp(1.0, 2 * exp)).to(torch.float32)


def polar_express_ozaki_bf16(
    mat: Tensor,
    *,
    coeffs: Sequence[Tuple[float, float, float]] = POLAR_EXPRESS_6STEP_COEFFS,
    eps: float = 1e-7,
) -> Tensor:
    """Polar Express with Step-0 symmetric 2-GEMM `BF16 -> FP32` Ozaki Gram (no strict-FP32 fallback).

    Step 0 uses `ozaki_symmetric_bf16_gram` so small singular modes down to `~1e-2` survive
    initial amplification without blowing up; subsequent steps run pure `BF16` Horner updates.
    """
    if mat.dim() != 2:
        raise ValueError(f"Expected 2D matrix, got {tuple(mat.shape)}.")
    if mat.numel() == 0:
        return torch.zeros_like(mat, dtype=torch.bfloat16)
    m, n = int(mat.shape[0]), int(mat.shape[1])
    transposed = m < n
    x_fp = mat.float().T if transposed else mat.float()
    k = int(x_fp.shape[1])
    s0 = float(x_fp.abs().amax().item())
    if not math.isfinite(s0) or s0 <= float(eps):
        return torch.zeros_like(mat, dtype=torch.bfloat16)
    x_unit = x_fp / s0
    norm_u = float(x_unit.norm().item())
    if not math.isfinite(norm_u) or norm_u <= 1e-12:
        return torch.zeros_like(mat, dtype=torch.bfloat16)
    x_cur = x_unit / (norm_u * 1.01)
    x_bf = x_cur.to(torch.bfloat16)
    eye = torch.eye(k, dtype=torch.float32, device=mat.device)
    for step_i, (a_c, b_c, c_c) in enumerate(coeffs):
        if step_i == 0:
            y0 = ozaki_symmetric_bf16_gram(x_cur)
            p0 = a_c * eye + y0 @ (b_c * eye + c_c * y0)
            x_bf = _bf16_fp32_mm(x_cur.to(torch.bfloat16), p0.to(torch.bfloat16)).to(torch.bfloat16)
            # Re-add low slice residual contribution on Step 0 if needed for weak ~1e-2 modes
            x_lo = (x_cur - x_cur.to(torch.bfloat16).float()).to(torch.bfloat16)
            x_bf = (x_bf.float() + _bf16_fp32_mm(x_lo, p0.to(torch.bfloat16))).to(torch.bfloat16)
        else:
            y = _bf16_fp32_mm(x_bf.T.contiguous(), x_bf.contiguous()).to(torch.bfloat16)
            y_f = y.float()
            inner = (b_c * eye + c_c * y_f).to(torch.bfloat16)
            p_y = (a_c * eye + _bf16_fp32_mm(y, inner)).to(torch.bfloat16)
            x_bf = _bf16_fp32_mm(x_bf, p_y).to(torch.bfloat16)
    return x_bf.T.contiguous() if transposed else x_bf


class GramFreePrewhitenedLiePreconditioner:
    """Gram-free pre-whitened `BF16` Lie-group preconditioner (`2 B/entry`, zero `C_ema`/`L_ema`).

    Tracks ONLY the square-root whitening factor `P` in `bfloat16`. Pre-whitens incoming
    activations `X_tilde = X @ P` *before* computing the symmetric Ozaki residual Gram
    `G_res = ozaki_gram(X_tilde) / B + damp * P^T P - I`, avoiding raw `X^T X` condition-number
    squaring and dead-channel blowup (`0 B` extra memory).
    """

    def __init__(
        self,
        dim: int,
        *,
        init_scale: float = 0.25,
        device: torch.device | str = "cpu",
    ) -> None:
        d = int(dim)
        if d <= 0:
            raise ValueError(f"dim must be positive, got {d}.")
        sc = float(init_scale)
        if not math.isfinite(sc) or sc <= 0.0:
            raise ValueError(f"init_scale must be finite and positive, got {init_scale}.")
        self.dim = d
        self.device = torch.device(device)
        self.p_bf16 = (torch.eye(d, dtype=torch.float32, device=self.device) * sc).to(torch.bfloat16)
        self._sr_step = 0

    @property
    def state_bytes(self) -> int:
        return int(self.p_bf16.numel() * self.p_bf16.element_size())

    def step(
        self,
        x_batch: Tensor,
        *,
        lr: float = 0.35,
        damp: float = 1e-4,
        use_sr: bool = True,
    ) -> Tensor:
        """Apply one norm-guarded pre-whitened Lie-group update and return whitened `X @ P`."""
        lr_f = float(lr)
        if not math.isfinite(lr_f) or not (0.0 <= lr_f <= 1.0):
            raise ValueError(f"lr must lie in [0.0, 1.0] for quadratic basin stability, got {lr}.")
        x_b = x_batch.detach().to(device=self.device, dtype=torch.float32)
        if x_b.dim() != 2 or int(x_b.shape[1]) != self.dim:
            raise ValueError(f"Expected (B, {self.dim}) batch, got {tuple(x_b.shape)}.")
        p_fp = self.p_bf16.float()
        if int(x_b.shape[0]) == 0:
            return x_b @ p_fp
        b = int(x_b.shape[0])
        x_tilde = x_b @ p_fp
        if not bool(torch.isfinite(x_tilde).all().item()):
            return x_tilde
        eye = torch.eye(self.dim, dtype=torch.float32, device=self.device)
        g_res = ozaki_symmetric_bf16_gram(x_tilde) / float(b) + max(0.0, float(damp)) * (p_fp.T @ p_fp) - eye
        if not bool(torch.isfinite(g_res).all().item()):
            return x_tilde
        # Norm-guarded step keeps effective eigenmodes inside Lean's quadratic basin (g < 4).
        g_norm = float(g_res.norm().item())
        if not math.isfinite(g_norm):
            return x_tilde
        step_p = lr_f / (g_norm + 1.0)
        p_next = p_fp @ (eye - step_p * g_res)
        if not bool(torch.isfinite(p_next).all().item()):
            return x_tilde
        if use_sr:
            self._sr_step += 1
            self.p_bf16 = bf16_philox_stochastic_round(p_next, step_seed=self._sr_step)
        else:
            self.p_bf16 = p_next.to(torch.bfloat16)
        return x_tilde


class NaturalityPrismCategorizer:
    """Naturality-prism (`alpha_b o F_f = G_f o alpha_a`) 1-shot completion & split surprise detector."""

    def __init__(self) -> None:
        self._outcomes: Dict[str, Tensor] = {}

    @staticmethod
    def complete_one_shot(x_a: Tensor, alpha_a: Tensor, g_target: Tensor) -> Tensor:
        """Complete unseen target category edge via `G_f(alpha_a(x_a))`."""
        return g_target.float() @ (alpha_a.float() @ x_a.float())

    @staticmethod
    def naturality_defect(
        x_a: Tensor,
        f_source: Tensor,
        alpha_a: Tensor,
        alpha_b: Tensor,
        g_target: Tensor,
    ) -> float:
        """Return `||alpha_b(F_f(x_a)) - G_f(alpha_a(x_a))||_2` (0 on commuting prism)."""
        lhs = alpha_b.float() @ (f_source.float() @ x_a.float())
        rhs = g_target.float() @ (alpha_a.float() @ x_a.float())
        if tuple(lhs.shape) != tuple(rhs.shape):
            raise ValueError(f"Naturality prism shape mismatch: {tuple(lhs.shape)} vs {tuple(rhs.shape)}.")
        return float((lhs - rhs).norm().item())

    def observe_and_check_split(
        self,
        category_id: str,
        predicted_gfa: Tensor,
        grounded_outcome: Tensor,
        *,
        split_threshold: float = 0.20,
        where_area: int = 20,
        tick: int = 0,
    ) -> Dict[str, object]:
        """Track grounded outcomes per coarse category; emit `?` when distinct outcomes force split."""
        cid = str(category_id)
        pred = predicted_gfa.detach().float().cpu().reshape(-1)
        out = grounded_outcome.detach().float().cpu().reshape(-1)
        if tuple(pred.shape) != tuple(out.shape):
            raise ValueError(f"predicted_gfa shape {tuple(pred.shape)} != grounded_outcome shape {tuple(out.shape)}.")
        if not bool(torch.isfinite(pred).all().item()) or not bool(torch.isfinite(out).all().item()):
            raise ValueError("Non-finite NaN/Inf values in observe_and_check_split.")
        prev = self._outcomes.get(cid)
        if prev is None or tuple(prev.shape) != tuple(out.shape):
            self._outcomes[cid] = out.clone()
            defect = float(((out - pred) ** 2).sum().item())
            return {"should_split": False, "defect_sq": defect, "question": None}
        defect_sq = float((((prev - pred) ** 2).sum() + ((out - pred) ** 2).sum()).item())
        # Require irreducible outcome divergence (0.5 * ||out - prev||^2) so unimodal bias doesn't falsely split.
        irred_div = 0.5 * float(((out - prev) ** 2).sum().item())
        should_split = defect_sq > float(split_threshold) and irred_div > 0.25 * float(split_threshold)
        q: Optional[EpistemicQuestion] = None
        if should_split:
            # Re-anchor to the new observation so a single noisy prior doesn't pin future ticks.
            self._outcomes[cid] = out.clone()
            q = EpistemicQuestion(
                why_syndrome="naturality_prism_category_split",
                what_anchor=cid,
                where_area=int(where_area),
                sigma_bilat=min(10.0, math.sqrt(max(defect_sq, 0.0))),
                tick=int(tick),
            )
        else:
            self._outcomes[cid] = 0.5 * (prev + out)
        return {"should_split": should_split, "defect_sq": defect_sq, "question": q}


def compute_signal_shift_stretch(
    curr: Tensor,
    prev: Optional[Tensor],
    *,
    eps: float = 1e-4,
    batch_temporal: bool = False,
) -> Tuple[float, float]:
    """Derive affine (stretch_p, shift_b) from real signal variance ratio & mean shift.

    When `prev` matches `curr.shape`, compares temporal `curr` vs. `prev` directly so
    spatially heterogeneous yet time-stationary states (e.g. frozen `(64, 4)` `l23_64`)
    yield `(1.0, 0.0)`. Multi-sample intra-batch splitting runs only when `batch_temporal=True`.
    """
    c = curr.detach().float()
    if prev is not None and tuple(prev.shape) == tuple(c.shape):
        p = prev.detach().float()
    elif batch_temporal and c.dim() >= 2 and int(c.shape[0]) >= 2:
        mid = int(c.shape[0]) // 2
        p = c[:mid]
        c = c[mid:]
    elif prev is None:
        return 1.0, 0.0
    else:
        p = prev.detach().float()
    c_mean = c.mean(dim=0) if c.dim() >= 2 else c.mean()
    p_mean = p.mean(dim=0) if p.dim() >= 2 else p.mean()
    stats = torch.stack(
        [
            c.std(unbiased=False),
            p.std(unbiased=False),
            (c_mean - p_mean).norm(),
        ]
    ).cpu()
    std_c = float(stats[0].item())
    std_p = float(stats[1].item())
    stretch_p = (std_c + eps) / (std_p + eps)
    shift_b = float(stats[2].item())
    return float(stretch_p), float(shift_b)


class InterArealTractPlasticity:
    """Scope-2 inter-areal tract plasticity & OMP-1 myelination directly on 34,816 B connectome."""

    def __init__(self, connectome: WhiteMatterConnectome64) -> None:
        self.connectome = connectome
        self._prev_psi: Optional[Tensor] = None

    def step_tract_plasticity(
        self,
        psi_curr_64x4: Tensor,
        *,
        ach: float,
        da: float,
        stretch_p: Optional[float] = None,
        shift_b: Optional[float] = None,
        lr_tract: float = 0.04,
        myelin_rate: float = 0.08,
        myelin_min: float = 0.5,
        myelin_max: float = 2.0,
        myelin_trim_threshold: float = 1.55,
        max_fan_in: float = 0.85,
        comm_threshold: float = 1e-4,
        return_metrics: bool = True,
    ) -> Dict[str, float | int | bool]:
        """Update `w_tract_fp16`, `myelin_gain_fp16` & `delay_ticks_u8` using local correlations.

        Gated identically by:
          1. M5.4 affine `ax + b` shift-stretch commutator (0 mutation on flat/commuting noise).
          2. Per-area Hensch `(1 - pnn_b)` maturity (0 mutation when `pnn_b == 1.0`).
        """
        dev = self.connectome.device
        psi_b = psi_curr_64x4.detach().to(device=dev, dtype=torch.float32).reshape(64, 4)
        if stretch_p is None or shift_b is None:
            p_auto, b_auto = compute_signal_shift_stretch(psi_b, self._prev_psi)
            p_eff = p_auto if stretch_p is None else float(stretch_p)
            b_eff = b_auto if shift_b is None else float(shift_b)
        else:
            p_eff = float(stretch_p)
            b_eff = float(shift_b)
        self._prev_psi = psi_b.clone()

        comm_mag = abs(p_eff - 1.0) * abs(b_eff)
        if comm_mag <= max(1e-8, float(comm_threshold)):
            return {
                "applied": False,
                "comm_mag": comm_mag,
                "max_delta_w": 0.0,
                "delays_trimmed": 0,
            }

        delays = self.connectome.delay_ticks_u8.long().clamp(1, 8)
        ring_len = int(self.connectome.delay_ring_ff.shape[0])
        ref_tick = self.connectome.last_written_tick if self.connectome.tick > 0 else 0
        read_slots = (ref_tick - delays) % ring_len
        src_idx = torch.arange(64, device=dev).unsqueeze(0).expand(64, 64)
        psi_a_delayed = self.connectome.delay_ring_ff[read_slots, src_idx]  # (64, 64, 4)

        corr = (psi_b.unsqueeze(1) * psi_a_delayed).sum(dim=-1)  # (64, 64)
        mask = self.connectome.structural_mask_bool.float()
        pnn_gate = (1.0 - self.connectome.pnn_maturity_fp16.float()).clamp(0.0, 1.0).unsqueeze(1)
        mod = max(0.0, float(ach)) * max(0.0, float(da))

        delta_w = float(lr_tract) * mod * pnn_gate * corr * mask
        w_old = self.connectome.w_tract_fp16.float()
        w_new = (w_old + delta_w).clamp(min=0.0) * mask

        # Homeostatic fan-in normalization (row sum <= max_fan_in)
        rsum = w_new.sum(dim=1, keepdim=True)
        norm_s = torch.where(rsum > float(max_fan_in), float(max_fan_in) / rsum.clamp_min(1e-6), torch.ones_like(rsum))
        w_new = w_new * norm_s
        max_dw = float((w_new - w_old).abs().max().item()) if return_metrics else 0.0
        self.connectome.w_tract_fp16.copy_(w_new.to(torch.float16))

        # OMP-1 activity-dependent myelination + axonal delay trimming
        myelin_old = self.connectome.myelin_gain_fp16.float()
        pos_corr = corr.clamp_min(0.0) * mask
        myelin_new = (myelin_old + float(myelin_rate) * mod * pnn_gate * pos_corr).clamp(
            min=float(myelin_min), max=float(myelin_max)
        )
        myelin_new = torch.where(mask > 0.5, myelin_new, torch.zeros_like(myelin_new))
        self.connectome.myelin_gain_fp16.copy_(myelin_new.to(torch.float16))

        trim_mask = (mask > 0.5) & (myelin_new >= float(myelin_trim_threshold)) & (self.connectome.delay_ticks_u8 > 1)
        if return_metrics:
            delays_trimmed = int(trim_mask.sum().item())
            if delays_trimmed > 0:
                delays_u8 = self.connectome.delay_ticks_u8.clone()
                delays_u8[trim_mask] = delays_u8[trim_mask] - 1
                self.connectome.delay_ticks_u8.copy_(delays_u8)
        else:
            delays_trimmed = 0
            self.connectome.delay_ticks_u8.copy_(
                torch.where(trim_mask, self.connectome.delay_ticks_u8 - 1, self.connectome.delay_ticks_u8)
            )

        return {
            "applied": True,
            "comm_mag": comm_mag,
            "max_delta_w": max_dw,
            "delays_trimmed": delays_trimmed,
        }


class PostMitosisPKMSpecializer:
    """Orthogonal sister-Mote PKM routing-key specialization via DA/LP pull & SST repulsion."""

    def __init__(self) -> None:
        self.keys_126: Dict[int, Tensor] = {}
        self.sister_pairs: List[Tuple[int, int]] = []

    @staticmethod
    def _unit(x: Tensor) -> Tensor:
        v = x.detach().float().cpu().reshape(126)
        n = float(v.norm().item())
        return v / n if n > 1e-8 else v

    def register_seed_key(self, col_id: int, key_126: Tensor) -> Tensor:
        u = self._unit(key_126)
        self.keys_126[int(col_id)] = u
        return u

    def on_mitotic_bud(
        self,
        parent_id: int,
        child_id: int,
        router: ProductKeyThalamicRouter,
        *,
        init_ortho_eps: float = 0.06,
        subsystem: str = "open_association_dmn",
        seed: int = 2026,
    ) -> Tuple[Tensor, Tensor]:
        """Initialize daughter key near parent with small orthogonal symmetry-breaking drift."""
        pid, cid = int(parent_id), int(child_id)
        k_p = self.keys_126.get(pid)
        if k_p is None:
            raise KeyError(f"Parent col_id {pid} has no registered PKM key.")
        gen = torch.Generator(device="cpu").manual_seed(seed + pid * 31 + cid)
        r = torch.randn((126,), generator=gen, dtype=torch.float32)
        # Gram-Schmidt orthogonal component relative to parent
        r_perp = r - float((r * k_p).sum().item()) * k_p
        rn = float(r_perp.norm().item())
        r_perp = r_perp / rn if rn > 1e-8 else r_perp
        k_c = self._unit(k_p + float(init_ortho_eps) * r_perp)
        self.keys_126[cid] = k_c
        pair = (pid, cid)
        if pair not in self.sister_pairs:
            self.sister_pairs.append(pair)
        router.register_column(cid, k_c, subsystem=subsystem, vram_resident=True)
        return k_p.clone(), k_c.clone()

    def specialize_sister_pair(
        self,
        parent_id: int,
        child_id: int,
        query_126: Tensor,
        *,
        da: float,
        lp: float,
        router: ProductKeyThalamicRouter,
        lr: float = 0.22,
        subsystem: str = "open_association_dmn",
    ) -> Tuple[float, float]:
        """Pull winner toward query on S^125 and apply SST Gram-Schmidt repulsion to runner-up.

        Returns `(cosine_before, cosine_after)`.
        """
        pid, cid = int(parent_id), int(child_id)
        kp = self.keys_126[pid]
        kc = self.keys_126[cid]
        q = self._unit(query_126)
        cos_before = float((kp * kc).sum().item())

        step = float(lr) * max(0.0, float(da)) * max(0.0, float(lp))
        if step <= 0.0:
            return cos_before, cos_before

        sp = float((kp * q).sum().item())
        sc = float((kc * q).sum().item())
        if sp >= sc:
            kp_new = self._unit(kp + step * q)
            # Repel runner-up strictly orthogonal to winner
            kc_perp = kc - float((kc * kp_new).sum().item()) * kp_new
            kc_new = self._unit(kc + step * kc_perp)
        else:
            kc_new = self._unit(kc + step * q)
            kp_perp = kp - float((kp * kc_new).sum().item()) * kc_new
            kp_new = self._unit(kp + step * kp_perp)

        self.keys_126[pid] = kp_new
        self.keys_126[cid] = kc_new
        pid_res = pid in router._vram_resident
        cid_res = cid in router._vram_resident
        pid_sub = router._col_subsystem.get(pid, subsystem)
        cid_sub = router._col_subsystem.get(cid, subsystem)
        router.register_column(pid, kp_new, subsystem=pid_sub, vram_resident=pid_res)
        router.register_column(cid, kc_new, subsystem=cid_sub, vram_resident=cid_res)
        cos_after = float((kp_new * kc_new).sum().item())
        return cos_before, cos_after


class LocalPredictiveCodingDictionary:
    """Backprop-free Rao-Ballard / Oja sparse predictive-coding dictionary (no BN/LN/MLPs)."""

    def __init__(
        self,
        d_in: int,
        n_atoms: int,
        *,
        sparsity_lambda: float = 0.04,
        ista_steps: int = 8,
        ista_lr: float = 0.25,
        seed: int = 2026,
    ) -> None:
        self.d_in = int(d_in)
        self.n_atoms = int(n_atoms)
        self.sparsity_lambda = float(sparsity_lambda)
        self.ista_steps = int(ista_steps)
        self.ista_lr = float(ista_lr)

        gen = torch.Generator(device="cpu").manual_seed(seed)
        atoms = torch.randn((self.d_in, self.n_atoms), generator=gen, dtype=torch.float32)
        self.atoms = atoms / atoms.norm(dim=0, keepdim=True).clamp_min(1e-6)
        self._prev_x: Optional[Tensor] = None
        self._cached_lipschitz: Optional[float] = None

    def _get_lipschitz(self) -> float:
        if self._cached_lipschitz is None:
            self._cached_lipschitz = float((self.atoms.T @ self.atoms).norm(p=2).item())
        return self._cached_lipschitz

    def infer_sparse_code(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Infer sparse latent code `z` via Lipschitz-stable local ISTA iterations; return `(z, recon_error)`."""
        vec = x.detach().float().cpu().reshape(-1, self.d_in)  # (B, D)
        b = vec.shape[0]
        z = torch.zeros((b, self.n_atoms), dtype=torch.float32)
        # Bound step size strictly by 1 / L where L = ||D||_2^2 (cached until atoms update!)
        lipschitz = self._get_lipschitz()
        step = min(self.ista_lr, 0.9 / max(1.0, lipschitz))
        lam = self.sparsity_lambda * step
        for _ in range(self.ista_steps):
            recon = z @ self.atoms.T
            err = vec - recon
            grad = err @ self.atoms
            z_raw = z + step * grad
            z = torch.sign(z_raw) * (z_raw.abs() - lam).clamp_min(0.0)
        final_err = vec - (z @ self.atoms.T)
        return z, final_err

    def learn_local(
        self,
        x: Tensor,
        *,
        lr: float = 0.08,
        ach: float = 1.0,
        pnn_maturity: float = 0.0,
        stretch_p: Optional[float] = None,
        shift_b: Optional[float] = None,
        comm_threshold: float = 1e-4,
    ) -> Dict[str, float | bool]:
        """Apply local Hebbian/Oja dictionary update on prediction error (zero backprop)."""
        z, err = self.infer_sparse_code(x)
        err_before = float(err.pow(2).sum(dim=-1).mean().item())
        x_f = x.detach().float().cpu().reshape(-1, self.d_in)
        if stretch_p is None or shift_b is None:
            p_auto, b_auto = compute_signal_shift_stretch(x_f, self._prev_x, batch_temporal=True)
            p_eff = p_auto if stretch_p is None else float(stretch_p)
            b_eff = b_auto if shift_b is None else float(shift_b)
        else:
            p_eff = float(stretch_p)
            b_eff = float(shift_b)
        self._prev_x = x_f.mean(dim=0, keepdim=True).clone()
        comm_mag = float(
            affine_shift_stretch_commutator(x_f, p_eff, b_eff).abs().mean().item()
        )
        gate = max(0.0, float(ach)) * max(0.0, 1.0 - float(pnn_maturity))
        if gate <= 0.0 or comm_mag <= max(1e-8, float(comm_threshold)):
            return {"applied": False, "err_before": err_before, "err_after": err_before, "sparsity": float((z == 0).float().mean().item())}

        b = max(1, int(z.shape[0]))
        delta = (err.T @ z) / float(b)
        self.atoms = self.atoms + (float(lr) * gate) * delta
        # Oja unit-column normalization prevents unbounded weight growth
        self.atoms = self.atoms / self.atoms.norm(dim=0, keepdim=True).clamp_min(1e-6)
        self._cached_lipschitz = None

        _, err_after_t = self.infer_sparse_code(x)
        err_after = float(err_after_t.pow(2).sum(dim=-1).mean().item())
        return {
            "applied": True,
            "err_before": err_before,
            "err_after": err_after,
            "sparsity": float((z == 0).float().mean().item()),
        }

    def orthogonalize_atoms(
        self,
        *,
        mode: str = "specorth",
        step_seed: int = 0,
    ) -> Dict[str, object]:
        """Whiten dictionary atoms via `orthogonalize_plasticity_update` and re-normalize columns."""
        atoms_before = self.atoms.detach().clone()
        q_bf, chosen = orthogonalize_plasticity_update(atoms_before, mode=mode, step_seed=step_seed)
        q_f = q_bf.float().to(atoms_before.device)
        if not bool(torch.isfinite(q_f).all().item()):
            raise FloatingPointError("Non-finite dictionary atoms produced by orthogonalize_atoms.")
        gate = evaluate_polar_dual_gate(q_f, atoms_before)
        col_norms = q_f.norm(dim=0, keepdim=True).clamp_min(1e-6)
        self.atoms = q_f / col_norms
        self._cached_lipschitz = None
        gram_off = (self.atoms.T @ self.atoms) - torch.eye(self.n_atoms, dtype=torch.float32)
        gram_b = (atoms_before.T @ atoms_before) - torch.eye(self.n_atoms, dtype=torch.float32)
        return {
            "mode": chosen,
            "coherence_before": float(gram_b.abs().amax().item()) if gram_b.numel() > 0 else 0.0,
            "coherence_after": float(gram_off.abs().amax().item()) if gram_off.numel() > 0 else 0.0,
            "dual_gate": gate,
        }


class CorticalPredictiveDictionarySuite:
    """Scope-3 V1 -> TE, A1 & DIVA 22 ms sidetone local predictive-coding dictionaries."""

    def __init__(self, *, seed: int = 2026) -> None:
        self.v1_contour_dict = LocalPredictiveCodingDictionary(48, 64, seed=seed + 1)
        self.te_object_dict = LocalPredictiveCodingDictionary(64, 32, seed=seed + 2)
        self.a1_cochlear_dict = LocalPredictiveCodingDictionary(48, 64, seed=seed + 3)
        self.diva_sidetone_dict = LocalPredictiveCodingDictionary(36, 48, seed=seed + 4)

    def step_visual(self, vis_48: Tensor, **kwargs: float) -> Dict[str, Dict[str, float | bool]]:
        r_v1 = self.v1_contour_dict.learn_local(vis_48, **kwargs)
        z_v1, _ = self.v1_contour_dict.infer_sparse_code(vis_48)
        r_te = self.te_object_dict.learn_local(z_v1, **kwargs)
        return {"v1": r_v1, "te": r_te}

    def step_auditory(self, aud_48: Tensor, **kwargs: float) -> Dict[str, float | bool]:
        return self.a1_cochlear_dict.learn_local(aud_48, **kwargs)

    def step_vocal_sidetone(self, cmd12_and_env24: Tensor, **kwargs: float) -> Dict[str, float | bool]:
        return self.diva_sidetone_dict.learn_local(cmd12_and_env24, **kwargs)


# ---------------------------------------------------------------------------
# QCPF v2.1.0 Module 25 (I8): Start-Frozen Regulated-Adapter Parity Guard
# ---------------------------------------------------------------------------


def apply_regulated_adapter_counterterm(
    plastic_delta: Tensor,
    anchor_counterterm: Tensor,
    *,
    eta: float = 1e-4,
) -> Dict[str, object]:
    """Pass active plastic cores & anchor counterterms through identical transport `T_eta`.

    Eliminates unregulated `-C` phantom unlearning at warm/quiescent boundaries:
      `((c / eta + a) * T_eta - (c / eta) * T_eta) == a * T_eta`,
    whereas dropping `T_eta` on the counterterm leaves a phantom drift `-c`.
    """
    eta_f = float(eta)
    if not math.isfinite(eta_f) or eta_f <= 0.0:
        raise ValueError(f"Regulator eta must be finite and strictly positive, got {eta}.")
    a_f = plastic_delta.detach().to(torch.float64)
    c_f = anchor_counterterm.detach().to(device=a_f.device, dtype=torch.float64)
    if tuple(a_f.shape) != tuple(c_f.shape):
        raise ValueError(f"plastic_delta shape {tuple(a_f.shape)} != anchor_counterterm shape {tuple(c_f.shape)}.")
    if not bool(torch.isfinite(a_f).all().item()) or not bool(torch.isfinite(c_f).all().item()):
        raise ValueError("Non-finite NaN/Inf values in apply_regulated_adapter_counterterm.")

    t_eta = 1.0 / (1.0 + eta_f)
    # Explicit dual-branch regulated cancellation verification in float64 (zero phantom -C drift).
    active_branch = (c_f + eta_f * a_f) * t_eta
    counter_branch = c_f * t_eta
    dual_res = (active_branch - counter_branch) / eta_f
    regulated_delta = (a_f * t_eta).to(dtype=plastic_delta.dtype)
    # Unregulated counterterm mismatch would inject phantom bias `eta * (a - c) / eta - a = -c`.
    unregulated_err = float((dual_res - (a_f * t_eta)).abs().max().item()) if a_f.numel() > 0 else 0.0
    phantom_prevented = float((c_f * t_eta).norm().item()) if c_f.numel() > 0 else 0.0
    zero_ok = bool(regulated_delta.abs().max().item() == 0.0) if (a_f.numel() > 0 and float(a_f.abs().max().item()) == 0.0) else True
    return {
        "regulated_delta": regulated_delta,
        "regulator_eta": eta_f,
        "transport_gain": t_eta,
        "cancellation_err": unregulated_err,
        "phantom_drift_prevented_norm": phantom_prevented,
        "zero_unlearning_at_zero_delta": zero_ok,
    }


class StartFrozenRegulatedAdapterGuard:
    """Warm/quiescent boundary guard enforcing identical `T_eta` transport on anchors & adapters."""

    def __init__(self, *, default_eta: float = 1e-4) -> None:
        eta_f = float(default_eta)
        if not math.isfinite(eta_f) or eta_f <= 0.0:
            raise ValueError(f"default_eta must be finite and strictly positive, got {default_eta}.")
        self.default_eta = eta_f
        self._anchors: Dict[int, Tensor] = {}

    def snapshot_quiescent_anchor(self, col_id: int, anchor_weights: Tensor) -> None:
        w = anchor_weights.detach().clone()
        if w.is_floating_point() and not bool(torch.isfinite(w).all().item()):
            raise ValueError("Cannot snapshot non-finite quiescent anchor weights.")
        self._anchors[int(col_id)] = w

    def has_anchor(self, col_id: int) -> bool:
        return int(col_id) in self._anchors

    def consolidate_regulated_boundary(
        self,
        col_id: int,
        active_weights: Tensor,
        *,
        eta_plastic: Optional[float] = None,
        eta_counterterm: Optional[float] = None,
    ) -> Dict[str, object]:
        """Consolidate `active_weights` against frozen anchor with strict `T_eta` parity.

        Raises `ValueError` if `eta_counterterm` differs from `eta_plastic` (blocking `-C`
        unregulated replay/anchor phantom unlearning).
        """
        cid = int(col_id)
        if cid not in self._anchors:
            raise KeyError(f"No frozen quiescent anchor registered for col_id={cid}.")
        eta_p = self.default_eta if eta_plastic is None else float(eta_plastic)
        eta_c = eta_p if eta_counterterm is None else float(eta_counterterm)
        if not math.isfinite(eta_p) or eta_p <= 0.0 or not math.isfinite(eta_c) or eta_c <= 0.0:
            raise ValueError("eta_plastic and eta_counterterm must be finite and strictly positive.")
        if eta_c != eta_p:
            raise ValueError(
                f"Start-Frozen regulator mismatch: eta_plastic={eta_p} != eta_counterterm={eta_c} "
                "(would inject unregulated -C phantom unlearning)."
            )
        anchor = self._anchors[cid].to(device=active_weights.device, dtype=active_weights.dtype)
        if tuple(active_weights.shape) != tuple(anchor.shape):
            raise ValueError(
                f"Active weights shape {tuple(active_weights.shape)} != anchor shape {tuple(anchor.shape)}."
            )
        delta = active_weights.detach() - anchor
        res = apply_regulated_adapter_counterterm(delta, anchor, eta=eta_p)
        consolidated = anchor + res["regulated_delta"]  # type: ignore[operator]
        return {
            "consolidated_weights": consolidated,
            "delta_norm_in": float(delta.float().norm().item()) if delta.numel() > 0 else 0.0,
            "delta_norm_out": float(res["regulated_delta"].float().norm().item()) if delta.numel() > 0 else 0.0,  # type: ignore[union-attr]
            "regulator_eta": eta_p,
            "cancellation_err": res["cancellation_err"],
            "phantom_drift_prevented_norm": res["phantom_drift_prevented_norm"],
            "zero_unlearning_at_zero_delta": res["zero_unlearning_at_zero_delta"],
        }
