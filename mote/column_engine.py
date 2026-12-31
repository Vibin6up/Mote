# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Tier-0 pinned L2 control plane, PyTorch reference & sparse 8-warp laminar Mote engine."""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

from mote.column_spec import (
    MOTE_V2_K_ACTIVE_MAX,
    TILE_FORMAT_V1,
    TILE_FORMAT_V2_POST_FP32,
    V2_ACTIVE_TILE_FORMATS,
    VALID_TILE_FORMATS,
    MoteColumnSpec,
    Tier0L2ControlPlaneSpec,
)
from mote.cuda_kernels import (
    configure_tier0_l2_persist,
    launch_laminar_sparse_step,
    launch_laminar_sparse_step_v2,
    reset_tier0_l2_persist,
)
from mote.nf4 import nf4_lut16_tensor


def _qmul(a: Tensor, b: Tensor) -> Tensor:
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack(
        [
            ax * bx - ay * by - az * bz - aw * bw,
            ax * by + ay * bx + az * bw - aw * bz,
            ax * bz - ay * bw + az * bx + aw * by,
            ax * bw + ay * bz - az * by + aw * bx,
        ],
        dim=-1,
    )


def default_laminar_nf4_taps_u32(device: torch.device | str = "cpu") -> Tensor:
    """Return neutral/excitatory (256,) int32 NF4 tap template (zero nibble=7, NEVER 0=-1.0)."""
    # Build on CPU first so we never issue 256 tiny CUDA scalar writes.
    taps_cpu = torch.empty((256,), dtype=torch.int32)
    # Canonical excitatory feedforward laminar relay:
    #   L4 (W0,W1) -> L2/3 (W2,W3) -> L5 (W4) -> L6 (W5) via inter-warp -32/+32 taps (k=4, k=5).
    for tid in range(256):
        w = tid >> 5
        lane = tid & 31
        word = 0
        for k in range(6):
            if w <= 5:
                if k == 4 and w in (2, 3, 4, 5):
                    nib = 13  # +0.5626 feedforward L4 -> L2/3 -> L5 -> L6
                elif k in (0, 1):
                    nib = 9   # +0.1609 mild local lateral coherence
                elif k == 5 and w in (0, 1):
                    nib = 10  # +0.2461 L4 -> L2/3 reciprocal boost
                else:
                    nib = 7   # exact 0.0 neutral (never -1.0!)
            elif w == 6:
                if k in (0, 1):
                    nib = 9   # +0.1609 PV local lateral coherence
                elif k == 4:
                    nib = 11  # +0.3379 L6 -> PV feedforward
                else:
                    nib = 7
            elif lane < 16:
                if k in (0, 1, 5):
                    nib = 9   # +0.1609 SST local lateral + wrap to L4 (0..15)
                elif k == 4:
                    nib = 10  # +0.2461 PV -> SST drive
                else:
                    nib = 7
            else:
                if k in (0, 1, 4):
                    nib = 8   # +0.0796 VIP mild local/recurrent drive
                elif k == 5:
                    nib = 10  # +0.2461 VIP wrap to L4 (16..31)
                else:
                    nib = 7
            word |= nib << (4 * k)
        taps_cpu[tid] = word
    return taps_cpu.to(device=device)


def _qmul_conj_rhs_wxyz(h: Tensor, q: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    hx, hy, hz, hw = h[..., 0], h[..., 1], h[..., 2], h[..., 3]
    qx, qy, qz, qw = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    tx = hx * qx + hy * qy + hz * qz + hw * qw
    ty = -hx * qy + hy * qx - hz * qw + hw * qz
    tz = -hx * qz + hy * qw + hz * qx - hw * qy
    tw = -hx * qw - hy * qz + hz * qy + hw * qx
    return tx, ty, tz, tw


def mote_laminar_sparse_step_pytorch(
    *,
    psi_pool: Tensor,
    nf4_taps_u32: Tensor,
    scales_fp16: Tensor,
    w_out_scale_fp16: Optional[Tensor] = None,
    bf16_overlay: Optional[Tensor] = None,
    omega_pool: Tensor,
    active_ids: Tensor,
    col_area_ids: Tensor,
    col_archetypes: Tensor,
    col_awake_slots: Tensor,
    col_ahp_mask: Tensor,
    areal_ff: Optional[Tensor] = None,
    areal_fb: Optional[Tensor] = None,
    steps: int = 1,
    dt: float = 0.025,
    gamma: float = 0.8,
    lambda_anc: float = 0.35,
    j_scale: float = 0.15,
    g_pv: float = 0.8,
    g_bac: float = 0.45,
    d_base: float = 0.5,
    wk_kappa: float = 0.25,
    phi_max: float = 0.96,
    gamma_ahp: float = 1.2,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact PyTorch FP32 reference matching `mote_laminar_sparse_step_kernel` (< 1e-6 parity)."""
    device = psi_pool.device
    n_motes = int(psi_pool.shape[0])
    max_awake = int(bf16_overlay.shape[0]) if bf16_overlay is not None else 0
    k_active = int(active_ids.numel())
    lut = nf4_lut16_tensor(device)

    tid = torch.arange(256, device=device, dtype=torch.long)
    warp_id = tid >> 5
    offsets = (-1, 1, -3, 3, -32, 32)
    nbr_signed = torch.stack([tid + off for off in offsets], dim=-1)  # (256, 6)
    nbr_idx = nbr_signed & 255

    out_phi_mean = torch.empty((k_active,), dtype=torch.float32, device=device)
    out_g_plast = torch.empty((k_active,), dtype=torch.float32, device=device)
    out_l23_err = torch.empty((k_active, 4), dtype=torch.float32, device=device)
    out_l5_out = torch.empty((k_active, 4), dtype=torch.float32, device=device)

    is_exc_mask = (warp_id <= 5).float().view(256, 1)
    is_l4 = (warp_id <= 1).float().view(256, 1)
    is_l5 = (warp_id == 4).float().view(256, 1)
    is_l56 = ((warp_id == 4) | (warp_id == 5)).float().view(256, 1)
    is_vip = (tid >= 240).float().view(256, 1)
    omega_scale = torch.where((warp_id == 4) | (warp_id == 5), 0.25, 1.0).float()
    half_dt_gamma = 0.5 * dt * gamma

    for b in range(k_active):
        col_id = int(active_ids[b].item())
        if col_id < 0 or col_id >= n_motes:
            raise IndexError(f"active_id {col_id} out of range [0, {n_motes}).")
        area_id = int(col_area_ids[col_id].item()) & 63
        archetype = int(col_archetypes[col_id].item()) & 3
        raw_awake = int(col_awake_slots[col_id].item())
        awake_slot = raw_awake if (0 <= raw_awake < max_awake) else -1
        ahp_on = int(col_ahp_mask[col_id].item()) != 0
        w_out_raw = float(w_out_scale_fp16[col_id].float().item()) if w_out_scale_fp16 is not None else 1.0
        w_out_s = min(16.0, max(1e-4, w_out_raw)) if math.isfinite(w_out_raw) else 1.0

        psi = psi_pool[col_id].float().clone()
        tap_word = nf4_taps_u32[col_id]
        w_sc_raw = scales_fp16[col_id].float()[warp_id].view(256, 1)
        w_scale = torch.where(torch.isfinite(w_sc_raw), w_sc_raw, torch.full_like(w_sc_raw, 0.25))

        w_taps = []
        for k in range(6):
            nib = ((tap_word >> (4 * k)) & 0xF).long()
            wk = lut[nib].unsqueeze(-1) * w_scale
            if awake_slot >= 0 and bf16_overlay is not None:
                wk = wk + bf16_overlay[awake_slot, :, k].float().unsqueeze(-1)
            w_taps.append(wk.squeeze(-1))
        w_mat = torch.stack(w_taps, dim=-1)  # (256, 6)
        if archetype == 2:
            # Strictly causal feedforward cerebellar mask (mask k=1,3,5 & negative wraps)
            w_mat = w_mat.clone()
            for k in range(6):
                if k in (1, 3, 5):
                    w_mat[:, k] = 0.0
                else:
                    neg_wrap = nbr_signed[:, k] < 0
                    w_mat[neg_wrap, k] = 0.0

        omega_eff = omega_pool[col_id].float() * omega_scale
        fib_t = 0.5 * dt * omega_eff
        fib_inv = 1.0 / (fib_t * fib_t + 1.0)
        rf_w = (1.0 - fib_t * fib_t) * fib_inv
        rf_z = (2.0 * fib_t) * fib_inv

        ff_drv = torch.zeros((256, 4), dtype=torch.float32, device=device)
        ff_te_mean = 0.0
        if areal_ff is not None:
            ff_drv[:64] = areal_ff[area_id, :64].float()
            ff_te_mean = float((ff_drv[:32, 1:] ** 2).sum(dim=-1).mean().item())
        fb_drv = torch.zeros((256, 4), dtype=torch.float32, device=device)
        fb_e_mean = 0.0
        if areal_fb is not None:
            fb_drv[128:160] = areal_fb[area_id, :32].float()
            fb_drv[240:256] = areal_fb[area_id, 16:32].float()
            fb_e_mean = float((fb_drv[128:160] ** 2).sum(dim=-1).mean().item())

        for _ in range(steps):
            phi_cur = (psi * psi).sum(dim=-1)
            l6_e = float(phi_cur[160:192].mean().item())
            pv_e = float(phi_cur[192:224].mean().item())
            sst_e = float(phi_cur[224:240].mean().item())
            pv_shunt = 1.0 / (1.0 + g_pv * pv_e)
            l6_prec = 0.5 * l6_e + 0.75

            r = torch.zeros((256, 4), dtype=torch.float32, device=device)
            for k in range(6):
                coeff = (w_mat[:, k] * j_scale).unsqueeze(-1)
                r = r + coeff * psi[nbr_idx[:, k]]

            exc_gain = is_exc_mask * pv_shunt + (1.0 - is_exc_mask)
            h = exc_gain * r
            h = h + (lambda_anc * l6_prec) * is_l4 * ff_drv
            if g_bac != 0.0:
                bac_s = (g_bac * phi_cur * (1.0 + 3.5 * fb_e_mean)).unsqueeze(-1)
                h = h + bac_s * is_l5 * fb_drv
            vip_nov = min(2.0, 3.5 * (ff_te_mean + fb_e_mean))
            h = h + is_vip * (lambda_anc * fb_drv + vip_nov * psi)
            sst_damp = 1.0 / (1.0 + 0.25 * sst_e)
            h = h * (is_l56 * sst_damp + (1.0 - is_l56))

            tx, ty, tz, tw = _qmul_conj_rhs_wxyz(h, psi)
            wx, wy, wz = half_dt_gamma * ty, half_dt_gamma * tz, half_dt_gamma * tw
            w2 = wx * wx + wy * wy + wz * wz
            over = w2 > 1.0
            s_jia = torch.where(over, torch.rsqrt(w2.clamp_min(1e-12)), torch.ones_like(w2))
            wx, wy, wz = wx * s_jia, wy * s_jia, wz * s_jia
            w2 = wx * wx + wy * wy + wz * wz
            inv_d = 1.0 / (1.0 + w2)
            rotor_l = torch.stack([(1.0 - w2) * inv_d, 2.0 * wx * inv_d, 2.0 * wy * inv_d, 2.0 * wz * inv_d], dim=-1)
            psi = _qmul(rotor_l, psi)

            psi = torch.stack(
                [
                    psi[:, 0] * rf_w - psi[:, 3] * rf_z,
                    psi[:, 1] * rf_w + psi[:, 2] * rf_z,
                    psi[:, 2] * rf_w - psi[:, 1] * rf_z,
                    psi[:, 3] * rf_w + psi[:, 0] * rf_z,
                ],
                dim=-1,
            )

            psi_fin = torch.isfinite(psi).all(dim=-1)
            m_abs = psi.abs().amax(dim=-1)
            pre_need = psi_fin & (m_abs > 1e18)
            if bool(pre_need.any().item()):
                pre = (1.0e6 / m_abs.clamp_min(1.0)).unsqueeze(-1)
                psi = torch.where(pre_need.unsqueeze(-1), psi * pre, psi)
            phi_raw = (psi * psi).sum(dim=-1)
            dead = ~((phi_raw >= 1e-12) & torch.isfinite(phi_raw))
            if bool(dead.any().item()):
                psi = psi.clone()
                psi[dead] = torch.tensor([0.2, 0.0, 0.0, 0.0], device=device, dtype=torch.float32)
                phi_raw = torch.where(dead, torch.full_like(phi_raw, 0.04), phi_raw)

            # Compute target phi_new from UNSCALED phi_raw FIRST (eliminates 0.04 <-> 0.96 pole flips!).
            far = (phi_raw < 0.04) | (phi_raw > phi_max)
            phi = phi_raw.clamp(min=0.04, max=phi_max)
            w_quad = phi * (1.0 - phi)
            d_eff = d_base * (1.0 + wk_kappa * w_quad)
            u_rad = torch.where(torch.isfinite(tx), torch.clamp(1.5 * tx, -1.0, 1.0), torch.zeros_like(tx))
            d_phi = dt * d_eff * w_quad * (2.0 * phi - 1.0)
            if d_base > 0.0:
                d_phi = d_phi + dt * (1.2 * d_base) * w_quad * u_rad - dt * (2.6 * d_base) * w_quad * (phi - 0.5)
            if ahp_on and gamma_ahp > 0.0:
                d_phi = d_phi - dt * gamma_ahp * (phi - 0.5)
            phi_new = (phi + d_phi).clamp(min=0.04, max=phi_max)

            if bool(far.any().item()):
                lo_rr = 0.25 * phi_new
                hi_rr = 4.0 * phi_new
                for _ in range(12):
                    tiny = far & (phi_raw < lo_rr)
                    if not bool(tiny.any().item()):
                        break
                    psi = torch.where(tiny.unsqueeze(-1), psi * 4.0, psi)
                    phi_raw = torch.where(tiny, phi_raw * 16.0, phi_raw)
                for _ in range(12):
                    huge = far & (phi_raw > hi_rr)
                    if not bool(huge.any().item()):
                        break
                    psi = torch.where(huge.unsqueeze(-1), psi * 0.25, psi)
                    phi_raw = torch.where(huge, phi_raw * 0.0625, phi_raw)
                still_far = far & ((phi_raw < lo_rr) | (phi_raw > hi_rr))
                if bool(still_far.any().item()):
                    rescue = torch.sqrt(phi_new / phi_raw.clamp_min(1e-30))
                    psi = torch.where(still_far.unsqueeze(-1), psi * rescue.unsqueeze(-1), psi)
                    phi_raw = torch.where(still_far, phi_new, phi_raw)

            sc1 = (phi_raw + 3.0 * phi_new) / (3.0 * phi_raw + phi_new)
            psi = psi * sc1.unsqueeze(-1)
            if bool(far.any().item()):
                phi_mid = (phi_raw * sc1 * sc1).clamp_min(1e-12)
                sc2 = (phi_mid + 3.0 * phi_new) / (3.0 * phi_mid + phi_new)
                psi = torch.where(far.unsqueeze(-1), psi * sc2.unsqueeze(-1), psi)
                phi_mid2 = (phi_mid * sc2 * sc2).clamp_min(1e-12)
                sc3 = (phi_mid2 + 3.0 * phi_new) / (3.0 * phi_mid2 + phi_new)
                psi = torch.where(far.unsqueeze(-1), psi * sc3.unsqueeze(-1), psi)

        psi_pool[col_id] = psi
        phi_end = (psi * psi).sum(dim=-1)
        out_phi_mean[b] = phi_end.mean()
        out_g_plast[b] = max(0.0, float(phi_end[240:256].mean().item()) - float(phi_end[224:240].mean().item()))
        out_l23_err[b] = psi[64:128].mean(dim=0) * w_out_s
        out_l5_out[b] = psi[128:160].mean(dim=0) * w_out_s

    return out_phi_mean, out_g_plast, out_l23_err, out_l5_out


def mote_laminar_sparse_step_v2_pytorch(
    *,
    psi_pool_bf16: Tensor,
    nf4_domega_u32: Tensor,
    scales_meta_fp16: Tensor,
    bf16_overlay: Optional[Tensor] = None,
    active_ids: Tensor,
    col_area_ids: Tensor,
    col_archetypes: Tensor,
    col_awake_slots: Tensor,
    col_ahp_mask: Tensor,
    areal_ff: Optional[Tensor] = None,
    areal_fb: Optional[Tensor] = None,
    steps: int = 1,
    dt: float = 0.025,
    gamma: float = 0.8,
    lambda_anc: float = 0.35,
    j_scale: float = 0.15,
    g_pv: float = 0.8,
    g_bac: float = 0.45,
    d_base: float = 0.5,
    wk_kappa: float = 0.25,
    phi_max: float = 0.96,
    gamma_ahp: float = 1.2,
    step_gain: float = 1.0,
    polish_enabled: bool = True,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact PyTorch reference matching `mote_laminar_sparse_step_v2_kernel` (4,096 B active tile)."""
    device = psi_pool_bf16.device
    n_motes = int(psi_pool_bf16.shape[0])
    max_awake = int(bf16_overlay.shape[0]) if bf16_overlay is not None else 0
    k_active = int(active_ids.numel())
    lut = nf4_lut16_tensor(device)

    tid = torch.arange(256, device=device, dtype=torch.long)
    warp_id = tid >> 5
    offsets = (-1, 1, -3, 3, -32, 32)
    nbr_signed = torch.stack([tid + off for off in offsets], dim=-1)
    nbr_idx = nbr_signed & 255

    out_phi_mean = torch.empty((k_active,), dtype=torch.float32, device=device)
    out_g_plast = torch.empty((k_active,), dtype=torch.float32, device=device)
    out_l23_err = torch.empty((k_active, 4), dtype=torch.float32, device=device)
    out_l5_out = torch.empty((k_active, 4), dtype=torch.float32, device=device)

    is_exc_mask = (warp_id <= 5).float().view(256, 1)
    is_l4 = (warp_id <= 1).float().view(256, 1)
    is_l5 = (warp_id == 4).float().view(256, 1)
    is_l56 = ((warp_id == 4) | (warp_id == 5)).float().view(256, 1)
    is_vip = (tid >= 240).float().view(256, 1)
    omega_scale = torch.where((warp_id == 4) | (warp_id == 5), 0.25, 1.0).float()
    half_dt_gamma = 0.5 * dt * gamma
    unit_mode = (d_base == 0.0 and gamma_ahp == 0.0 and phi_max >= 1.0)

    for b in range(k_active):
        col_id = int(active_ids[b].item())
        if col_id < 0 or col_id >= n_motes:
            raise IndexError(f"active_id {col_id} out of range [0, {n_motes}).")
        area_id = int(col_area_ids[col_id].item()) & 63
        archetype = int(col_archetypes[col_id].item()) & 3
        raw_awake = int(col_awake_slots[col_id].item())
        awake_slot = raw_awake if (0 <= raw_awake < max_awake) else -1
        ahp_on = int(col_ahp_mask[col_id].item()) != 0

        meta = scales_meta_fp16[col_id].float()
        w_sc_raw = meta[:8][warp_id].view(256, 1)
        w_scale = torch.where(torch.isfinite(w_sc_raw), w_sc_raw, torch.full_like(w_sc_raw, 0.25))
        w_out_raw = float(meta[8].item())
        w_out_s = min(16.0, max(1e-4, w_out_raw)) if math.isfinite(w_out_raw) else 1.0
        om_min = float(meta[9].item())
        om_span = float(meta[10].item())

        psi = psi_pool_bf16[col_id].float().clone()
        # Step-0 sanitization matching v2 CUDA kernel (blocks NaN/Inf & extreme BF16 ||psi|| >= 1.85e19).
        nsq0 = (psi * psi).sum(dim=-1)
        bad0 = ~((nsq0 >= 1e-12) & (nsq0 <= 1e24) & torch.isfinite(nsq0))
        if bool(bad0.any().item()):
            reseed = torch.tensor([1.0, 0.0, 0.0, 0.0] if unit_mode else [0.2, 0.0, 0.0, 0.0], device=device)
            psi = torch.where(bad0.unsqueeze(-1), reseed, psi)
        packed_word = nf4_domega_u32[col_id]
        d_om_u8 = ((packed_word >> 24) & 0xFF).float()
        omega_raw = om_min + (d_om_u8 * (1.0 / 255.0)) * om_span

        w_taps = []
        for k in range(6):
            nib = ((packed_word >> (4 * k)) & 0xF).long()
            wk = lut[nib].unsqueeze(-1) * w_scale
            if awake_slot >= 0 and bf16_overlay is not None:
                wk = wk + bf16_overlay[awake_slot, :, k].float().unsqueeze(-1)
            w_taps.append(wk.squeeze(-1))
        w_mat = torch.stack(w_taps, dim=-1)
        if archetype == 2:
            w_mat = w_mat.clone()
            for k in range(6):
                if k in (1, 3, 5):
                    w_mat[:, k] = 0.0
                else:
                    w_mat[nbr_signed[:, k] < 0, k] = 0.0

        omega_eff = omega_raw * omega_scale
        fib_t = 0.5 * dt * omega_eff
        fib_inv = 1.0 / (fib_t * fib_t + 1.0)
        rf_w = (1.0 - fib_t * fib_t) * fib_inv
        rf_z = (2.0 * fib_t) * fib_inv

        ff_drv = torch.zeros((256, 4), dtype=torch.float32, device=device)
        ff_te_mean = 0.0
        if areal_ff is not None:
            ff_drv[:64] = areal_ff[area_id, :64].float()
            ff_te_mean = float((ff_drv[:32, 1:] ** 2).sum(dim=-1).mean().item())
        fb_drv = torch.zeros((256, 4), dtype=torch.float32, device=device)
        fb_e_mean = 0.0
        if areal_fb is not None:
            fb_drv[128:160] = areal_fb[area_id, :32].float()
            fb_drv[240:256] = areal_fb[area_id, 16:32].float()
            fb_e_mean = float((fb_drv[128:160] ** 2).sum(dim=-1).mean().item())

        for _ in range(steps):
            phi_cur = (psi * psi).sum(dim=-1)
            l6_e = float(phi_cur[160:192].mean().item())
            pv_e = float(phi_cur[192:224].mean().item())
            sst_e = float(phi_cur[224:240].mean().item())
            pv_shunt = 1.0 / (1.0 + g_pv * pv_e)
            l6_prec = 0.5 * l6_e + 0.75

            r = torch.zeros((256, 4), dtype=torch.float32, device=device)
            if j_scale != 0.0:
                for k in range(6):
                    coeff = (w_mat[:, k] * j_scale).unsqueeze(-1)
                    r = r + coeff * psi[nbr_idx[:, k]]

            exc_gain = is_exc_mask * pv_shunt + (1.0 - is_exc_mask)
            h = exc_gain * r
            h = h + (lambda_anc * l6_prec) * is_l4 * ff_drv
            if g_bac != 0.0:
                bac_s = (g_bac * phi_cur * (1.0 + 3.5 * fb_e_mean)).unsqueeze(-1)
                h = h + bac_s * is_l5 * fb_drv
            vip_nov = min(2.0, 3.5 * (ff_te_mean + fb_e_mean))
            h = h + is_vip * (lambda_anc * fb_drv + vip_nov * psi)
            sst_damp = 1.0 / (1.0 + 0.25 * sst_e)
            h = h * (is_l56 * sst_damp + (1.0 - is_l56))

            tx, ty, tz, tw = _qmul_conj_rhs_wxyz(h, psi)
            wx, wy, wz = half_dt_gamma * ty, half_dt_gamma * tz, half_dt_gamma * tw
            w2 = wx * wx + wy * wy + wz * wz
            over = w2 > 1.0
            s_jia = torch.where(over, torch.rsqrt(w2.clamp_min(1e-12)), torch.ones_like(w2))
            wx, wy, wz = wx * s_jia, wy * s_jia, wz * s_jia
            w2 = wx * wx + wy * wy + wz * wz
            inv_d = 1.0 / (1.0 + w2)
            rotor_l = torch.stack([(1.0 - w2) * inv_d, 2.0 * wx * inv_d, 2.0 * wy * inv_d, 2.0 * wz * inv_d], dim=-1)
            psi = _qmul(rotor_l, psi)
            psi = torch.stack(
                [
                    psi[:, 0] * rf_w - psi[:, 3] * rf_z,
                    psi[:, 1] * rf_w + psi[:, 2] * rf_z,
                    psi[:, 2] * rf_w - psi[:, 1] * rf_z,
                    psi[:, 3] * rf_w + psi[:, 0] * rf_z,
                ],
                dim=-1,
            )
            if step_gain != 1.0:
                psi = psi * float(step_gain)

            psi = psi.to(torch.bfloat16).float()
            phi_raw = (psi * psi).sum(dim=-1)
            if unit_mode:
                bad = ~((phi_raw >= 1e-12) & torch.isfinite(phi_raw))
                if bool(bad.any().item()):
                    psi = torch.where(bad.unsqueeze(-1), torch.tensor([1.0, 0.0, 0.0, 0.0], device=device), psi)
                    phi_raw = torch.where(bad, torch.ones_like(phi_raw), phi_raw)
                if polish_enabled:
                    oob = (phi_raw < 0.5) | (phi_raw > 1.5)
                    if bool(oob.any().item()):
                        rs = torch.rsqrt(phi_raw.clamp_min(1e-12)).unsqueeze(-1)
                        psi = torch.where(oob.unsqueeze(-1), psi * rs, psi)
                        phi_raw = (psi * psi).sum(dim=-1)
                    pol = (1.5 - 0.5 * phi_raw).unsqueeze(-1)
                    psi = (psi * pol).to(torch.bfloat16).float()
            else:
                psi_fin = torch.isfinite(psi).all(dim=-1)
                m_abs = psi.abs().amax(dim=-1)
                pre_need = psi_fin & (m_abs > 1e18)
                if bool(pre_need.any().item()):
                    pre = (1.0e6 / m_abs.clamp_min(1.0)).unsqueeze(-1)
                    psi = torch.where(pre_need.unsqueeze(-1), psi * pre, psi)
                    phi_raw = (psi * psi).sum(dim=-1)
                bad = ~((phi_raw >= 1e-12) & torch.isfinite(phi_raw))
                if bool(bad.any().item()):
                    psi = torch.where(bad.unsqueeze(-1), torch.tensor([0.2, 0.0, 0.0, 0.0], device=device), psi)
                    phi_raw = torch.where(bad, torch.full_like(phi_raw, 0.04), phi_raw)
                far = (phi_raw < 0.04) | (phi_raw > phi_max)
                phi = phi_raw.clamp(min=0.04, max=phi_max)
                w_quad = phi * (1.0 - phi)
                d_eff = d_base * (1.0 + wk_kappa * w_quad)
                u_rad = torch.where(torch.isfinite(tx), torch.clamp(1.5 * tx, -1.0, 1.0), torch.zeros_like(tx))
                d_phi = dt * d_eff * w_quad * (2.0 * phi - 1.0)
                if d_base > 0.0:
                    d_phi = d_phi + dt * (1.2 * d_base) * w_quad * u_rad - dt * (2.6 * d_base) * w_quad * (phi - 0.5)
                if ahp_on and gamma_ahp > 0.0:
                    d_phi = d_phi - dt * gamma_ahp * (phi - 0.5)
                phi_new = (phi + d_phi).clamp(min=0.04, max=phi_max)
                if bool(far.any().item()):
                    lo_rr = 0.25 * phi_new
                    hi_rr = 4.0 * phi_new
                    for _ in range(12):
                        tiny = far & (phi_raw < lo_rr)
                        if not bool(tiny.any().item()):
                            break
                        psi = torch.where(tiny.unsqueeze(-1), psi * 4.0, psi)
                        phi_raw = torch.where(tiny, phi_raw * 16.0, phi_raw)
                    for _ in range(12):
                        huge = far & (phi_raw > hi_rr)
                        if not bool(huge.any().item()):
                            break
                        psi = torch.where(huge.unsqueeze(-1), psi * 0.25, psi)
                        phi_raw = torch.where(huge, phi_raw * 0.0625, phi_raw)
                    still_far = far & ((phi_raw < lo_rr) | (phi_raw > hi_rr))
                    if bool(still_far.any().item()):
                        rescue = torch.sqrt(phi_new / phi_raw.clamp_min(1e-30))
                        psi = torch.where(still_far.unsqueeze(-1), psi * rescue.unsqueeze(-1), psi)
                        phi_raw = torch.where(still_far, phi_new, phi_raw)
                sc1 = (phi_raw + 3.0 * phi_new) / (3.0 * phi_raw + phi_new)
                psi = psi * sc1.unsqueeze(-1)
                if bool(far.any().item()):
                    phi_mid = (phi_raw * sc1 * sc1).clamp_min(1e-12)
                    sc2 = (phi_mid + 3.0 * phi_new) / (3.0 * phi_mid + phi_new)
                    psi = torch.where(far.unsqueeze(-1), psi * sc2.unsqueeze(-1), psi)
                    phi_mid2 = (phi_mid * sc2 * sc2).clamp_min(1e-12)
                    sc3 = (phi_mid2 + 3.0 * phi_new) / (3.0 * phi_mid2 + phi_new)
                    psi = torch.where(far.unsqueeze(-1), psi * sc3.unsqueeze(-1), psi)
                if polish_enabled:
                    nsq = (psi * psi).sum(dim=-1)
                    r_ratio = nsq / phi_new.clamp_min(1e-6)
                    safe_p = torch.isfinite(r_ratio) & (r_ratio >= 0.5) & (r_ratio <= 1.5)
                    pol = torch.where(safe_p, 1.5 - 0.5 * r_ratio, torch.ones_like(r_ratio)).unsqueeze(-1)
                    psi = psi * pol
                psi = psi.to(torch.bfloat16).float()

        psi_pool_bf16[col_id] = psi.to(torch.bfloat16)
        phi_end = (psi * psi).sum(dim=-1)
        out_phi_mean[b] = phi_end.mean()
        out_g_plast[b] = max(0.0, float(phi_end[240:256].mean().item()) - float(phi_end[224:240].mean().item()))
        out_l23_err[b] = psi[64:128].mean(dim=0) * w_out_s
        out_l5_out[b] = psi[128:160].mean(dim=0) * w_out_s

    return out_phi_mean, out_g_plast, out_l23_err, out_l5_out


_LIVE_TIER0_PLANES: "weakref.WeakSet[Tier0ControlPlane]" = weakref.WeakSet()


class Tier0ControlPlane:
    """Exact 818 KiB (837,632 B) contiguous L2-pinned Tier-0 control plane."""

    def __init__(
        self,
        spec: Tier0L2ControlPlaneSpec | None = None,
        device: torch.device | str = "cuda:0",
        pin_l2: bool = True,
    ) -> None:
        self.spec = spec or Tier0L2ControlPlaneSpec()
        if not self.spec.is_valid():
            raise ValueError("Invalid Tier0L2ControlPlaneSpec.")
        self.device = torch.device(device)
        self.buffer = torch.zeros((self.spec.total_bytes,), dtype=torch.uint8, device=self.device)
        self.l2_pin_rc: int = 0
        self.last_reset_rc: int = 0
        self._pinned = False
        _LIVE_TIER0_PLANES.add(self)

        off = 0

        def _slice(nbytes: int) -> Tensor:
            nonlocal off
            view = self.buffer[off : off + nbytes]
            off += nbytes
            return view

        self.areal_cavities_raw = _slice(self.spec.areal_dual_band_cavities_bytes)
        self.gnw_callosum_raw = _slice(self.spec.global_workspace_callosum_bytes)
        self.white_matter_raw = _slice(self.spec.inter_areal_white_matter_bytes)
        self.pkm_codebooks_raw = _slice(self.spec.pkm_thalamic_router_bytes)
        self.theta_gamma_wm_raw = _slice(self.spec.lisman_idiart_theta_gamma_wm_bytes)
        self.btsp_ring_raw = _slice(self.spec.btsp_eligibility_ring_bytes)
        self.opal_sc_crus_raw = _slice(self.spec.topographic_opal_sc_crus_rrns_bytes)

        # (band=2, area=64, slot=128, vec=4): [0] (FF) and [1] (FB) are contiguous inside pinned L2!
        self.areal_cavities = self.areal_cavities_raw.view(torch.float32).view(2, 64, 128, 4)
        self.gnw_bus = self.gnw_callosum_raw[: 16_384].view(torch.float32).view(2, 512, 4)
        self.pkm_codebooks = self.pkm_codebooks_raw[: 3 * 1024 * 42 * 2].view(torch.float16).view(3, 1024, 42)
        self.theta_gamma_wm = self.theta_gamma_wm_raw.view(torch.float32).view(8, 512, 4)
        self.btsp_ring = self.btsp_ring_raw.view(torch.uint8).view(128, 1024)
        # 128 floats (512 B) carved cleanly from existing 32,768 B opal_sc_crus_raw region (0 B added!)
        self.area_trace_det = self.opal_sc_crus_raw[:512].view(torch.float32).view(64, 2)
        self.area_trace_det[:, 0].fill_(-0.5)  # Default ATTRACTING_SPIRAL trace
        self.area_trace_det[:, 1].fill_(1.0)   # Default ATTRACTING_SPIRAL det

        if pin_l2 and self.device.type == "cuda":
            self.l2_pin_rc = configure_tier0_l2_persist(self.buffer)
            self._pinned = (self.l2_pin_rc == 0)

    def close(self) -> None:
        if self._pinned and self.device.type == "cuda":
            dev_idx = self.device.index or 0
            other_live_pinned = any(
                (other is not self)
                and getattr(other, "_pinned", False)
                and getattr(other, "device", torch.device("cpu")).type == "cuda"
                and ((getattr(other, "device").index or 0) == dev_idx)
                for other in list(_LIVE_TIER0_PLANES)
            )
            if other_live_pinned:
                self._pinned = False
                self.last_reset_rc = 0
                return
            rc = int(reset_tier0_l2_persist(dev_idx))
            self.last_reset_rc = rc
            if rc != 0:
                raise RuntimeError(f"reset_tier0_l2_persist failed on cuda:{dev_idx} with rc={rc}.")
            self._pinned = False

    @property
    def nbytes(self) -> int:
        return int(self.buffer.numel())

    def zero_reset(self) -> None:
        self.buffer.zero_()


@dataclass
class MotePoolStepSummary:
    phi_mean: Tensor
    g_plast: Tensor
    l23_err: Tensor
    l5_out: Tensor
    launch_rc: int


class SparseMoteColumnPool:
    """VRAM-resident contiguous pool of uniform 8-warp laminar 256-spinor Motes."""

    def __init__(
        self,
        n_motes: int,
        *,
        device: torch.device | str = "cuda:0",
        spec: MoteColumnSpec | None = None,
        control_plane: Optional[Tier0ControlPlane] = None,
        max_awake: int = 10_000,
        tile_format: Optional[str] = None,
    ) -> None:
        self.n_motes = int(n_motes)
        self.max_awake = int(max_awake)
        if spec is not None:
            if tile_format is not None and spec.tile_format != tile_format:
                raise ValueError(f"spec.tile_format={spec.tile_format!r} conflicts with tile_format={tile_format!r}.")
            self.spec = spec
        else:
            fmt = TILE_FORMAT_V1 if tile_format is None else str(tile_format)
            if fmt not in VALID_TILE_FORMATS:
                raise ValueError(f"Unknown tile_format {fmt!r}; expected one of {VALID_TILE_FORMATS}.")
            self.spec = MoteColumnSpec(tile_format=fmt)
        self.tile_format = self.spec.tile_format
        self.is_v2 = self.tile_format in V2_ACTIVE_TILE_FORMATS
        self.k_active_max = MOTE_V2_K_ACTIVE_MAX if self.is_v2 else 256
        self.device = torch.device(device)
        self.control_plane = control_plane or Tier0ControlPlane(device=self.device)

        self.col_area_ids = torch.zeros((self.n_motes,), dtype=torch.int32, device=self.device)
        self.col_archetypes = torch.zeros((self.n_motes,), dtype=torch.uint8, device=self.device)
        self.col_awake_slots = torch.full((self.n_motes,), -1, dtype=torch.int32, device=self.device)
        self.col_ahp_mask = torch.zeros((self.n_motes,), dtype=torch.uint8, device=self.device)
        self._free_awake_slots: list[int] = list(range(self.max_awake - 1, -1, -1))
        self._awake_slot_owner: list[int] = [-1] * self.max_awake

        self.out_phi_mean = torch.zeros((self.k_active_max,), dtype=torch.float32, device=self.device)
        self.out_g_plast = torch.zeros((self.k_active_max,), dtype=torch.float32, device=self.device)
        self.out_l23_err = torch.zeros((self.k_active_max, 4), dtype=torch.float32, device=self.device)
        self.out_l5_out = torch.zeros((self.k_active_max, 4), dtype=torch.float32, device=self.device)

        self.bf16_overlay = torch.zeros((self.max_awake, 256, 6), dtype=torch.bfloat16, device=self.device)

        if self.is_v2:
            # Exact 4,096 B/Mote active tile layout (ZERO dead FP32 omega_pool allocation!):
            #   2,048 B BF16x4 psi + 1,024 B uint32 (24b NF4 + 8b d_omega) + 1,024 B FP16/BF16 meta/Moose
            # Meta slot layout (512 x FP16 = 1,024 B, 8-byte aligned Moose rotor at offset 24 B):
            #   [0:8]   8 x FP16 warp NF4 scales
            #   [8]     FP16 w_out_scale
            #   [9]     FP16 om_min
            #   [10]    FP16 om_span
            #   [11]    reserved pad (keeps offset 24 B 8-byte aligned)
            #   [12:16] 4 x BF16 Moose U link rotor (view(torch.bfloat16))
            #   [16]    FP16 Moose stiffness f_ab
            #   [17]    uint16 two_o_code / flags
            self.psi_pool_bf16 = torch.zeros((self.n_motes, 256, 4), dtype=torch.bfloat16, device=self.device)
            self.psi_pool_bf16[..., 0] = 0.70703125  # Phi ~ 0.50 equator in BF16
            base_taps = default_laminar_nf4_taps_u32(device=self.device) & 0xFFFFFF
            self.nf4_domega_u32 = base_taps.unsqueeze(0).expand(self.n_motes, 256).contiguous()
            self.scales_meta_fp16 = torch.zeros((self.n_motes, 512), dtype=torch.float16, device=self.device)
            self.scales_meta_fp16[:, :8].fill_(0.25)   # 8 warp NF4 scales
            self.scales_meta_fp16[:, 8].fill_(1.0)     # w_out_scale
            self.scales_meta_fp16[:, 9].fill_(1.0)     # om_min
            self.scales_meta_fp16[:, 10].fill_(0.0)    # om_span
            # Write BF16 1.0 (0x3F80), NOT FP16 1.0 (0x3C00 = 2^-7 in BF16!)
            self.scales_meta_fp16[:, 12:16].view(torch.bfloat16)[:, 0].fill_(1.0)
            self.scales_meta_fp16[:, 16].fill_(1.0)    # Moose stiffness f_ab
            # Lightweight views (no extra VRAM allocated!)
            self.psi_pool = self.psi_pool_bf16
            self.nf4_taps_u32 = self.nf4_domega_u32
            self.scales_fp16 = self.scales_meta_fp16[:, :8]
            self.w_out_scale_fp16 = self.scales_meta_fp16[:, 8]
            self.omega_pool = None  # Zero dead FP32 allocation on v2!
        else:
            self.psi_pool = torch.zeros((self.n_motes, 256, 4), dtype=torch.float32, device=self.device)
            self.psi_pool[..., 0] = 0.70710678  # resting sub-unit Phi = 0.50 equator
            self.nf4_taps_u32 = default_laminar_nf4_taps_u32(device=self.device).unsqueeze(0).expand(self.n_motes, 256).contiguous()
            self.scales_fp16 = torch.full((self.n_motes, 8), 0.25, dtype=torch.float16, device=self.device)
            # Per-column outgoing wave readout scale (halved on mitotic budding for exact Step-0 invariance)
            self.w_out_scale_fp16 = torch.ones((self.n_motes,), dtype=torch.float16, device=self.device)
            self.omega_pool = torch.ones((self.n_motes, 256), dtype=torch.float32, device=self.device)

    def acquire_awake_slot(self, col_id: int, overlay: Optional[object] = None) -> int:
        """Allocate a unique BF16 awake overlay slot without modulo aliasing."""
        cid = int(col_id)
        existing = int(self.col_awake_slots[cid].item())
        if 0 <= existing < self.max_awake and self._awake_slot_owner[existing] == cid:
            return existing
        if not self._free_awake_slots:
            return -1
        slot = self._free_awake_slots.pop()
        self._awake_slot_owner[slot] = cid
        self.col_awake_slots[cid] = slot
        self.bf16_overlay[slot].zero_()
        if overlay is not None and hasattr(overlay, "elig_bf16"):
            overlay.elig_bf16[slot].zero_()  # type: ignore[attr-defined]
        return slot

    def release_awake_slot(self, col_id: int, overlay: Optional[object] = None) -> int:
        """Release a column's BF16 awake slot back to the O(1) free stack."""
        cid = int(col_id)
        slot = int(self.col_awake_slots[cid].item())
        self.col_awake_slots[cid] = -1
        if 0 <= slot < self.max_awake and self._awake_slot_owner[slot] == cid:
            self._awake_slot_owner[slot] = -1
            self.bf16_overlay[slot].zero_()
            if overlay is not None and hasattr(overlay, "elig_bf16"):
                overlay.elig_bf16[slot].zero_()  # type: ignore[attr-defined]
            self._free_awake_slots.append(slot)
            return slot
        return -1

    def rebuild_awake_slot_table(self) -> None:
        """Reconstruct `_awake_slot_owner` and `_free_awake_slots` from `col_awake_slots`."""
        self._awake_slot_owner = [-1] * self.max_awake
        slots_cpu = self.col_awake_slots.detach().cpu().tolist()
        for cid, raw_slot in enumerate(slots_cpu):
            s = int(raw_slot)
            if 0 <= s < self.max_awake and self._awake_slot_owner[s] == -1:
                self._awake_slot_owner[s] = cid
            elif s >= 0:
                self.col_awake_slots[cid] = -1
        self._free_awake_slots = [s for s in range(self.max_awake - 1, -1, -1) if self._awake_slot_owner[s] == -1]

    @property
    def total_neurons(self) -> int:
        return self.n_motes * 256

    def step_sparse(
        self,
        active_ids: Tensor,
        *,
        areal_ff: Optional[Tensor] = None,
        areal_fb: Optional[Tensor] = None,
        steps: int = 1,
        dt: float = 0.025,
        gamma: float = 0.8,
        lambda_anc: float = 0.35,
        j_scale: float = 0.15,
        g_pv: float = 0.8,
        g_bac: float = 0.45,
        d_base: float = 0.5,
        wk_kappa: float = 0.25,
        phi_max: float = 0.96,
        gamma_ahp: float = 1.2,
        step_gain: float = 1.0,
        polish_enabled: bool = True,
        use_cuda_kernel: bool = True,
        clone_outputs: bool = True,
        validate_ids: bool = True,
        stream: Optional[torch.cuda.Stream] = None,
    ) -> MotePoolStepSummary:
        k = int(active_ids.numel())
        if active_ids.ndim != 1:
            raise ValueError(f"active_ids must be 1D, got shape {tuple(active_ids.shape)}.")
        if active_ids.is_floating_point() or active_ids.dtype == torch.bool:
            raise TypeError(f"active_ids must have integer dtype, got {active_ids.dtype}.")
        if k <= 0 or k > self.k_active_max:
            raise ValueError(f"K_active must lie in [1, {self.k_active_max}] for {self.tile_format}, got {k}.")
        if validate_ids:
            # Validate on the ORIGINAL un-narrowed integer tensor before int32 conversion (prevents 2^32 wrap!).
            raw_ids_cpu = active_ids.detach().cpu().tolist()
            if min(raw_ids_cpu) < 0 or max(raw_ids_cpu) >= self.n_motes:
                raise IndexError("active_ids contains out-of-range column index.")
            if len(set(raw_ids_cpu)) != k:
                raise ValueError("active_ids must contain unique column IDs (no duplicate-block write race).")
        ids_i32 = (
            active_ids
            if (active_ids.device == self.device and active_ids.dtype == torch.int32 and active_ids.is_contiguous())
            else active_ids.to(device=self.device, dtype=torch.int32).contiguous()
        )

        # Pass contiguous pinned Tier-0 slices directly (zero DRAM .contiguous() copy!).
        ff_c: Optional[Tensor] = None
        ff_stride = 64
        if areal_ff is not None:
            ff_c = (
                areal_ff
                if (areal_ff.device == self.device and areal_ff.dtype == torch.float32 and areal_ff.is_contiguous())
                else areal_ff.to(self.device, dtype=torch.float32).contiguous()
            )
            if tuple(ff_c.shape) not in ((64, 64, 4), (64, 128, 4)):
                raise ValueError(f"areal_ff must have shape (64, 64, 4) or (64, 128, 4), got {tuple(ff_c.shape)}.")
            ff_stride = int(ff_c.shape[1])

        fb_c: Optional[Tensor] = None
        fb_stride = 32
        if areal_fb is not None:
            fb_c = (
                areal_fb
                if (areal_fb.device == self.device and areal_fb.dtype == torch.float32 and areal_fb.is_contiguous())
                else areal_fb.to(self.device, dtype=torch.float32).contiguous()
            )
            if tuple(fb_c.shape) not in ((64, 32, 4), (64, 128, 4)):
                raise ValueError(f"areal_fb must have shape (64, 32, 4) or (64, 128, 4), got {tuple(fb_c.shape)}.")
            fb_stride = int(fb_c.shape[1])

        if self.is_v2:
            if use_cuda_kernel and self.device.type == "cuda":
                with torch.cuda.device(self.device):
                    caller_stream = torch.cuda.current_stream(self.device)
                    exec_stream = stream if stream is not None else caller_stream
                    if stream is not None:
                        ids_i32.record_stream(exec_stream)
                        if ff_c is not None:
                            ff_c.record_stream(exec_stream)
                        if fb_c is not None:
                            fb_c.record_stream(exec_stream)
                    with torch.cuda.stream(exec_stream):
                        rc = launch_laminar_sparse_step_v2(
                            psi_pool_bf16=self.psi_pool_bf16,
                            nf4_domega_u32=self.nf4_domega_u32,
                            scales_meta_fp16=self.scales_meta_fp16,
                            bf16_overlay=self.bf16_overlay,
                            active_ids=ids_i32,
                            col_area_ids=self.col_area_ids,
                            col_archetypes=self.col_archetypes,
                            col_awake_slots=self.col_awake_slots,
                            col_ahp_mask=self.col_ahp_mask,
                            areal_ff=ff_c,
                            areal_fb=fb_c,
                            out_phi_mean=self.out_phi_mean,
                            out_g_plast=self.out_g_plast,
                            out_l23_err=self.out_l23_err,
                            out_l5_out=self.out_l5_out,
                            n_motes=self.n_motes,
                            max_awake=self.max_awake,
                            steps=steps,
                            ff_stride=ff_stride,
                            fb_stride=fb_stride,
                            dt=dt,
                            gamma=gamma,
                            lambda_anc=lambda_anc,
                            j_scale=j_scale,
                            g_pv=g_pv,
                            g_bac=g_bac,
                            d_base=d_base,
                            wk_kappa=wk_kappa,
                            phi_max=phi_max,
                            gamma_ahp=gamma_ahp,
                            step_gain=step_gain,
                            polish_enabled=polish_enabled,
                            stream=exec_stream,
                        )
                        if rc != 0:
                            raise RuntimeError(f"launch_mote_laminar_sparse_step_v2 failed with CUDA error {rc}.")
                        if clone_outputs:
                            pm_out = self.out_phi_mean[:k].clone()
                            gp_out = self.out_g_plast[:k].clone()
                            l23_out = self.out_l23_err[:k].clone()
                            l5_out = self.out_l5_out[:k].clone()
                        else:
                            pm_out = self.out_phi_mean[:k]
                            gp_out = self.out_g_plast[:k]
                            l23_out = self.out_l23_err[:k]
                            l5_out = self.out_l5_out[:k]
                    if stream is not None:
                        caller_stream.wait_stream(exec_stream)
                        if clone_outputs:
                            pm_out.record_stream(caller_stream)
                            gp_out.record_stream(caller_stream)
                            l23_out.record_stream(caller_stream)
                            l5_out.record_stream(caller_stream)
                return MotePoolStepSummary(
                    phi_mean=pm_out,
                    g_plast=gp_out,
                    l23_err=l23_out,
                    l5_out=l5_out,
                    launch_rc=rc,
                )
            pm, gp, l23, l5 = mote_laminar_sparse_step_v2_pytorch(
                psi_pool_bf16=self.psi_pool_bf16,
                nf4_domega_u32=self.nf4_domega_u32,
                scales_meta_fp16=self.scales_meta_fp16,
                bf16_overlay=self.bf16_overlay,
                active_ids=ids_i32,
                col_area_ids=self.col_area_ids,
                col_archetypes=self.col_archetypes,
                col_awake_slots=self.col_awake_slots,
                col_ahp_mask=self.col_ahp_mask,
                areal_ff=ff_c,
                areal_fb=fb_c,
                steps=steps,
                dt=dt,
                gamma=gamma,
                lambda_anc=lambda_anc,
                j_scale=j_scale,
                g_pv=g_pv,
                g_bac=g_bac,
                d_base=d_base,
                wk_kappa=wk_kappa,
                phi_max=phi_max,
                gamma_ahp=gamma_ahp,
                step_gain=step_gain,
                polish_enabled=polish_enabled,
            )
            return MotePoolStepSummary(phi_mean=pm, g_plast=gp, l23_err=l23, l5_out=l5, launch_rc=0)

        if use_cuda_kernel and self.device.type == "cuda":
            with torch.cuda.device(self.device):
                caller_stream = torch.cuda.current_stream(self.device)
                exec_stream = stream if stream is not None else caller_stream
                if stream is not None:
                    ids_i32.record_stream(exec_stream)
                    if ff_c is not None:
                        ff_c.record_stream(exec_stream)
                    if fb_c is not None:
                        fb_c.record_stream(exec_stream)
                with torch.cuda.stream(exec_stream):
                    rc = launch_laminar_sparse_step(
                        psi_pool=self.psi_pool,
                        nf4_taps_u32=self.nf4_taps_u32,
                        scales_fp16=self.scales_fp16,
                        w_out_scale_fp16=self.w_out_scale_fp16,
                        bf16_overlay=self.bf16_overlay,
                        omega_pool=self.omega_pool,
                        active_ids=ids_i32,
                        col_area_ids=self.col_area_ids,
                        col_archetypes=self.col_archetypes,
                        col_awake_slots=self.col_awake_slots,
                        col_ahp_mask=self.col_ahp_mask,
                        areal_ff=ff_c,
                        areal_fb=fb_c,
                        out_phi_mean=self.out_phi_mean,
                        out_g_plast=self.out_g_plast,
                        out_l23_err=self.out_l23_err,
                        out_l5_out=self.out_l5_out,
                        n_motes=self.n_motes,
                        max_awake=self.max_awake,
                        steps=steps,
                        ff_stride=ff_stride,
                        fb_stride=fb_stride,
                        dt=dt,
                        gamma=gamma,
                        lambda_anc=lambda_anc,
                        j_scale=j_scale,
                        g_pv=g_pv,
                        g_bac=g_bac,
                        d_base=d_base,
                        wk_kappa=wk_kappa,
                        phi_max=phi_max,
                        gamma_ahp=gamma_ahp,
                        stream=exec_stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f"launch_mote_laminar_sparse_step failed with CUDA error {rc}.")
                    if clone_outputs:
                        pm_out = self.out_phi_mean[:k].clone()
                        gp_out = self.out_g_plast[:k].clone()
                        l23_out = self.out_l23_err[:k].clone()
                        l5_out = self.out_l5_out[:k].clone()
                    else:
                        pm_out = self.out_phi_mean[:k]
                        gp_out = self.out_g_plast[:k]
                        l23_out = self.out_l23_err[:k]
                        l5_out = self.out_l5_out[:k]
                if stream is not None:
                    caller_stream.wait_stream(exec_stream)
                    if clone_outputs:
                        pm_out.record_stream(caller_stream)
                        gp_out.record_stream(caller_stream)
                        l23_out.record_stream(caller_stream)
                        l5_out.record_stream(caller_stream)
            return MotePoolStepSummary(
                phi_mean=pm_out,
                g_plast=gp_out,
                l23_err=l23_out,
                l5_out=l5_out,
                launch_rc=rc,
            )

        pm, gp, l23, l5 = mote_laminar_sparse_step_pytorch(
            psi_pool=self.psi_pool,
            nf4_taps_u32=self.nf4_taps_u32,
            scales_fp16=self.scales_fp16,
            w_out_scale_fp16=self.w_out_scale_fp16,
            bf16_overlay=self.bf16_overlay,
            omega_pool=self.omega_pool,
            active_ids=ids_i32,
            col_area_ids=self.col_area_ids,
            col_archetypes=self.col_archetypes,
            col_awake_slots=self.col_awake_slots,
            col_ahp_mask=self.col_ahp_mask,
            areal_ff=ff_c,
            areal_fb=fb_c,
            steps=steps,
            dt=dt,
            gamma=gamma,
            lambda_anc=lambda_anc,
            j_scale=j_scale,
            g_pv=g_pv,
            g_bac=g_bac,
            d_base=d_base,
            wk_kappa=wk_kappa,
            phi_max=phi_max,
            gamma_ahp=gamma_ahp,
        )
        return MotePoolStepSummary(phi_mean=pm, g_plast=gp, l23_err=l23, l5_out=l5, launch_rc=0)

    def decode_v2_omega(self, col_id: int) -> Tensor:
        """Decode `(256,)` float32 carrier frequencies on-demand from packed v2 tile."""
        cid = int(col_id)
        if not self.is_v2:
            assert self.omega_pool is not None
            return self.omega_pool[cid].float()
        om_min = self.scales_meta_fp16[cid, 9].float()
        om_span = self.scales_meta_fp16[cid, 10].float()
        d_om_u8 = ((self.nf4_domega_u32[cid] >> 24) & 0xFF).float()
        return om_min + (d_om_u8 * (1.0 / 255.0)) * om_span

    def encode_v2_omega(self, col_id: int, omega_256: Tensor) -> None:
        """Encode `(256,)` float32 carrier frequencies into v2 `(om_min, om_span, 8-bit d_omega)`."""
        cid = int(col_id)
        if not self.is_v2:
            assert self.omega_pool is not None
            self.omega_pool[cid].copy_(omega_256.to(self.device, dtype=torch.float32).reshape(256))
            return
        om = omega_256.detach().to(device=self.device, dtype=torch.float32).reshape(256)
        om_min = om.amin().to(torch.float16)
        om_span = (om.amax() - om.amin()).clamp_min(0.0).to(torch.float16)
        self.scales_meta_fp16[cid, 9] = om_min
        self.scales_meta_fp16[cid, 10] = om_span
        span_f = float(om_span.float().item())
        if span_f > 1e-8:
            d_u8 = torch.clamp(((om - om_min.float()) / span_f * 255.0).round(), 0, 255).to(torch.int32)
        else:
            d_u8 = torch.zeros((256,), dtype=torch.int32, device=self.device)
        taps = self.nf4_domega_u32[cid] & 0xFFFFFF
        self.nf4_domega_u32[cid].copy_(taps | (d_u8 << 24))

    def bind_shared_cohort_template(self, template_col_id: int, cohort_col_ids: Tensor) -> int:
        """Share one canonical NF4 intra-column tap template across a cohort of distinct area Motes."""
        tid = int(template_col_id)
        if not (0 <= tid < self.n_motes):
            raise IndexError(f"template_col_id {tid} out of range [0, {self.n_motes}).")
        ids = cohort_col_ids.detach().to(device=self.device, dtype=torch.long).reshape(-1)
        if ids.numel() == 0:
            return 0
        if bool(((ids < 0) | (ids >= self.n_motes)).any().item()):
            raise IndexError(f"cohort_col_ids contains out-of-range col_id (expected [0, {self.n_motes})).")
        tmpl_taps = (self.nf4_domega_u32[tid] & 0xFFFFFF).clone() if self.is_v2 else self.nf4_taps_u32[tid].clone()
        tmpl_scales = self.scales_fp16[tid].clone()
        if self.is_v2:
            keep_om = self.nf4_domega_u32[ids] & ~0xFFFFFF
            self.nf4_domega_u32[ids] = tmpl_taps.unsqueeze(0) | keep_om
        else:
            self.nf4_taps_u32[ids] = tmpl_taps.unsqueeze(0).expand(ids.numel(), -1)
        self.scales_fp16[ids] = tmpl_scales.unsqueeze(0).expand(ids.numel(), -1)
        return int(ids.numel())


class SharedOperator64AreaCohort(torch.nn.Module):
    """Shared-operator 64-area communicating-mote cohort with fixed rank-1 white-matter tracts.

    Shares one core operator across 64 distinct persistent area states linked by scalar
    self-retention and rank-1 tracts (u_{ba} v_{ba}^T), achieving >20x parameter compression
    vs. 64 separate blocks while preserving antisymmetric (x, -x) working registers that
    pooled Hyperloop averaging annihilates identically.
    """

    def __init__(
        self,
        n_areas: int = 64,
        d_state: int = 256,
        n_tracts: int = 256,
        keep: float = 0.90,
        gain: float = 0.08,
        dtype: torch.dtype = torch.float64,
        seed: int = 20261230,
    ) -> None:
        super().__init__()
        self.n_areas = int(n_areas)
        self.d_state = int(d_state)
        self.n_tracts = int(n_tracts)
        self.keep = float(keep)
        self.gain = float(gain)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.shared_core = torch.nn.Parameter(torch.eye(self.d_state, dtype=dtype))
        u_raw = torch.randn((self.n_tracts, self.d_state), generator=gen, dtype=dtype)
        v_raw = torch.randn((self.n_tracts, self.d_state), generator=gen, dtype=dtype)
        self.register_buffer("tract_u", u_raw / u_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        self.register_buffer("tract_v", v_raw / v_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        src = torch.arange(self.n_tracts, dtype=torch.long) % self.n_areas
        dst = (src + 1 + (torch.arange(self.n_tracts, dtype=torch.long) // self.n_areas)) % self.n_areas
        self.register_buffer("src_areas", src)
        self.register_buffer("dst_areas", dst)
        self.register_buffer("tract_gains", torch.full((self.n_tracts,), self.gain, dtype=dtype))

    @staticmethod
    def parameter_compression_audit(
        n_areas: int = 64,
        d_state: int = 256,
        n_tracts: int = 256,
    ) -> Dict[str, float]:
        shared_params = float(d_state * d_state + n_tracts * (2 * d_state + 1))
        separate_params = float(n_areas * d_state * d_state)
        return {
            "shared_params": shared_params,
            "separate_params": separate_params,
            "compression_ratio": separate_params / max(shared_params, 1.0),
        }

    @staticmethod
    def pooled_bottleneck_mean(area_states: Tensor) -> Tensor:
        return area_states.mean(dim=0)

    def step_cohort(self, area_states: Tensor, *, steps: int = 1) -> Tensor:
        """Advance persistent area states via shared operator + scalar retention + rank-1 tracts."""
        cur = area_states
        dev, dt = cur.device, cur.dtype
        core = self.shared_core.to(device=dev, dtype=dt)
        u_t = self.tract_u.to(device=dev, dtype=dt)
        v_t = self.tract_v.to(device=dev, dtype=dt)
        src = self.src_areas.to(device=dev)
        dst = self.dst_areas.to(device=dev)
        gains = self.tract_gains.to(device=dev, dtype=dt)
        for _ in range(max(1, int(steps))):
            base = cur @ core.T
            proj = (cur[src] * v_t).sum(dim=-1, keepdim=True) * gains.unsqueeze(-1)
            msg = torch.zeros_like(cur)
            msg.index_add_(0, dst, proj * u_t)
            cur = self.keep * base + msg
        return cur


def classify_area_phase_portrait(tau_tr: float, delta_det: float, eps: float = 1e-9) -> str:
    """Classify a 2-float (tau_a, Delta_a) pair into the 6 canonical linear phase portraits."""
    t = float(tau_tr)
    d = float(delta_det)
    e = float(eps)
    if d < -e:
        return "SADDLE"
    if abs(t) <= e and d > e:
        return "CENTER"
    disc = t * t - 4.0 * d
    if t < -e:
        return "ATTRACTING_SPIRAL" if disc < -e else "ATTRACTING_NODE"
    if t > e:
        return "REPELLING_SPIRAL" if disc < -e else "REPELLING_NODE"
    return "CENTER"


class AreaPhasePortraitSwitch:
    """Per-area 2-float (tau_a, Delta_a) neuromodulatory switch (128 floats = 512 B across 64 areas)."""

    def __init__(self, backing_64x2: Optional[Tensor] = None) -> None:
        if backing_64x2 is None:
            buf = torch.empty((64, 2), dtype=torch.float32)
            buf[:, 0].fill_(-0.5)
            buf[:, 1].fill_(1.0)
            self.tau_delta = buf
        else:
            if tuple(backing_64x2.shape) != (64, 2) or backing_64x2.dtype != torch.float32:
                raise ValueError(f"Expected (64, 2) float32 tensor, got {tuple(backing_64x2.shape)} {backing_64x2.dtype}.")
            self.tau_delta = backing_64x2
        td_cpu = self.tau_delta.detach().cpu().tolist()
        self._tau_cpu: List[float] = [float(r[0]) for r in td_cpu]
        self._delta_cpu: List[float] = [float(r[1]) for r in td_cpu]

    def sync_from_backing(self) -> None:
        td_cpu = self.tau_delta.detach().cpu().tolist()
        self._tau_cpu = [float(r[0]) for r in td_cpu]
        self._delta_cpu = [float(r[1]) for r in td_cpu]

    @property
    def nbytes(self) -> int:
        return int(self.tau_delta.numel() * self.tau_delta.element_size())

    def set_area_regime(self, area_id: int, tau_tr: float, delta_det: float) -> str:
        idx = int(area_id) & 63
        tf = float(tau_tr)
        df = float(delta_det)
        self._tau_cpu[idx] = tf
        self._delta_cpu[idx] = df
        self.tau_delta[idx, 0] = tf
        self.tau_delta[idx, 1] = df
        return classify_area_phase_portrait(tf, df)

    def get_area_regime(self, area_id: int) -> str:
        idx = int(area_id) & 63
        return classify_area_phase_portrait(self._tau_cpu[idx], self._delta_cpu[idx])

    def step_cayley_midpoint(
        self,
        x2: Tensor,
        area_id: int,
        *,
        dt: float = 0.05,
        steps: int = 1,
        nonlinear_cap: bool = False,
    ) -> Tuple[Tensor, Dict[str, float]]:
        """Step companion matrix A=[[0, 1], [-Delta_a, tau_a]] via exact symplectic Cayley midpoint."""
        idx = int(area_id) & 63
        t = self._tau_cpu[idx]
        d = self._delta_cpu[idx]
        h = 0.5 * float(dt)
        denom = 1.0 - h * t + h * h * d
        if abs(denom) < 1e-12:
            raise ValueError("Singular Cayley midpoint step for given (tau, Delta, dt).")
        c00 = ((1.0 - h * t) - h * h * d) / denom
        c01 = ((1.0 - h * t) * h + h * (1.0 + h * t)) / denom
        c10 = (-2.0 * h * d) / denom
        c11 = (-h * h * d + (1.0 + h * t)) / denom
        cay = torch.tensor([[c00, c01], [c10, c11]], dtype=torch.float64, device=x2.device)

        xv = x2.to(dtype=torch.float64).clone()
        if xv.numel() == 0:
            return xv.to(dtype=x2.dtype), {
                "regime": classify_area_phase_portrait(t, d),  # type: ignore[dict-item]
                "energy_start": 0.0,
                "energy_end": 0.0,
                "energy_drift": 0.0,
                "sign_flips": 0.0,
            }
        e0 = float((abs(d) * xv[..., 0] ** 2 + xv[..., 1] ** 2).mean().item())
        sign_flips = 0
        prev_s = float(xv[..., 0].reshape(-1)[0].item())
        for _ in range(max(1, int(steps))):
            xv = xv @ cay.T
            if nonlinear_cap:
                r2 = (xv * xv).sum(dim=-1, keepdim=True)
                xv = xv / (1.0 + 0.5 * r2)
            cur_s = float(xv[..., 0].reshape(-1)[0].item())
            if cur_s * prev_s < 0.0:
                sign_flips += 1
            if cur_s != 0.0:
                prev_s = cur_s
        e_end = float((abs(d) * xv[..., 0] ** 2 + xv[..., 1] ** 2).mean().item())
        return xv.to(dtype=x2.dtype), {
            "regime": classify_area_phase_portrait(t, d),  # type: ignore[dict-item]
            "energy_start": e0,
            "energy_end": e_end,
            "energy_drift": abs(e_end - e0),
            "sign_flips": float(sign_flips),
        }


@dataclass(frozen=True)
class Laminar3DVorticityReport:
    """Module 27 finite-horizon 3D laminar vorticity & Lamb-helicity governor report.

    Discrete engineering control diagnostic modeled after clean-room algebraic identities
    in `Mote.BiphasicCombinatorTesseractAnd3DLaminarVorticity` (NOT a Clay Millennium claim).
    """

    enstrophy_z: float
    stretching_s: float
    palinstrophy_y: float
    viscous_nu: float
    c4_const: float
    energy_e: float
    viscous_absorption_ok: bool
    lamb_norm_sq: float
    beltrami_defect_sq: float
    lamb_ellipse_residual: float
    krylov_chirality_bound_ok: bool
    recommended_damp_scale: float


def compute_laminar_3d_vorticity_governor(
    velocity_3: Tensor,
    strain_3x3: Tensor,
    vorticity_3: Tensor,
    *,
    viscous_nu: float = 0.25,
    c4_const: float = 1.0,
) -> Laminar3DVorticityReport:
    """Evaluate 3D viscous absorption floor, Krylov chirality bound & Lamb-helicity ellipse.

    Exact algebraic checks (computed in `float64`):
      - Young `3/4 - 1/4` viscous absorption floor: `C4 * E * Y <= nu^4 => S <= nu * Z`
      - Eigenframe Krylov chirality bound: `27 * K^2 <= Delta * W^3`
      - Lamb-vector/helicity ellipse: `J^2 + W * F^2 = X^2 * D`, Beltrami lock iff `X^2 == 0`
        where `X = W * V - H^2`, `J = |(v x omega) . (S omega)|`, `F = omega . (S omega)`,
        `W = |omega|^2`, `V = |v|^2`, `H = v . omega`, `D = |S omega|^2`.
    """
    v = velocity_3.detach().to(dtype=torch.float64).reshape(-1, 3)
    om = vorticity_3.detach().to(dtype=torch.float64).reshape(-1, 3)
    s_in = strain_3x3.detach().to(dtype=torch.float64).reshape(-1, 3, 3)
    if v.shape[0] == 0 or om.shape[0] != v.shape[0] or s_in.shape[0] != v.shape[0]:
        raise ValueError("velocity_3, vorticity_3, and strain_3x3 must share a positive leading batch size.")
    if not (
        bool(torch.isfinite(v).all().item())
        and bool(torch.isfinite(om).all().item())
        and bool(torch.isfinite(s_in).all().item())
    ):
        raise ValueError("Non-finite input passed to compute_laminar_3d_vorticity_governor.")

    # Enforce symmetric trace-free strain S for exact gradient-witness algebra.
    s_sym = 0.5 * (s_in + s_in.transpose(-1, -2))
    tr = s_sym.diagonal(dim1=-2, dim2=-1).sum(dim=-1, keepdim=True) / 3.0
    s_tf = s_sym - tr.unsqueeze(-1) * torch.eye(3, dtype=torch.float64, device=s_sym.device)

    nu = max(1e-6, float(viscous_nu))
    c4 = max(1e-6, float(c4_const))

    # Exact algebraic `checkV4` Lamb-helicity ellipse identity (computed in float64):
    #   A = S_tf + A_skew with mCurl(A) = omega, B = 2*S_tf, G = ||A||_F^2, P = om . (A*om),
    #   L = |om x (A*om)|^2, D = (2G - W)W^2 - 3P^2 - 4L, H = om . v, x = om x v, X = |x|^2,
    #   J = W * (x . B*x) + P * X, F = 2W * (x . A*v) - WX - 2H * (x . A*om)
    #   => J^2 + W * F^2 == X^2 * D identically.
    a_skew = torch.zeros_like(s_tf)
    a_skew[:, 2, 1] = 0.5 * om[:, 0]
    a_skew[:, 1, 2] = -0.5 * om[:, 0]
    a_skew[:, 0, 2] = 0.5 * om[:, 1]
    a_skew[:, 2, 0] = -0.5 * om[:, 1]
    a_skew[:, 1, 0] = 0.5 * om[:, 2]
    a_skew[:, 0, 1] = -0.5 * om[:, 2]
    a_mat = s_tf + a_skew
    b_mat = 2.0 * s_tf

    s_om = torch.einsum("bij,bj->bi", s_tf, om)
    a_om = torch.einsum("bij,bj->bi", a_mat, om)
    a_v = torch.einsum("bij,bj->bi", a_mat, v)
    x_vec = torch.linalg.cross(om, v, dim=-1)
    w_sq = (om * om).sum(dim=-1)
    v_sq = (v * v).sum(dim=-1)
    g_sq = (a_mat * a_mat).sum(dim=(-2, -1))
    p_val = (om * a_om).sum(dim=-1)
    om_x_aom = torch.linalg.cross(om, a_om, dim=-1)
    l_val = (om_x_aom * om_x_aom).sum(dim=-1)
    d_raw = (2.0 * g_sq - w_sq) * (w_sq * w_sq) - 3.0 * (p_val * p_val) - 4.0 * l_val
    h_val = (om * v).sum(dim=-1)
    x_val = (x_vec * x_vec).sum(dim=-1)
    bx_vec = torch.einsum("bij,bj->bi", b_mat, x_vec)
    j_val = w_sq * (x_vec * bx_vec).sum(dim=-1) + p_val * x_val
    f_val = 2.0 * w_sq * (x_vec * a_v).sum(dim=-1) - w_sq * x_val - 2.0 * h_val * (x_vec * a_om).sum(dim=-1)
    lhs = j_val * j_val + w_sq * (f_val * f_val)
    rhs = (x_val * x_val) * d_raw
    denom = torch.maximum(lhs.abs(), rhs.abs()).clamp_min(1.0)
    ellipse_res = float(((lhs - rhs).abs() / denom).max().item())

    # Krylov chirality discriminant bound in 3D symmetric trace-free eigenframe:
    #   K = det([om, S*om, S^2*om]), Delta = disc(charpoly(S)) = 4*p^3 - 27*q^2 >= 0 for real sym S
    s2_om = torch.einsum("bij,bj->bi", s_tf, s_om)
    k_val = (om * torch.linalg.cross(s_om, s2_om, dim=-1)).sum(dim=-1)
    s2 = torch.matmul(s_tf, s_tf)
    p_inv = 0.5 * s2.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    q_inv = torch.linalg.det(s_tf)
    delta_sym = (4.0 * p_inv.pow(3) - 27.0 * q_inv.pow(2)).clamp_min(0.0)
    krylov_ok = bool((27.0 * k_val.pow(2) <= delta_sym * w_sq.pow(3) + 1e-9 * (1.0 + delta_sym * w_sq.pow(3))).all().item())

    e_row = 0.5 * v_sq
    z_row = 0.5 * w_sq
    s_row = (om * s_om).sum(dim=-1).abs()
    d_sq = (s_om * s_om).sum(dim=-1)
    energy_e = float(e_row.mean().item())
    enstrophy_z = float(z_row.mean().item())
    stretching_s = float(s_row.mean().item())
    # Finite-horizon proxy palinstrophy Y = |S*om|^2 (dimensionally compatible check)
    palinstrophy_y = float(d_sq.mean().item())
    poincare_ok = (palinstrophy_y ** 2 <= energy_e * enstrophy_z + 1e-15) and bool(
        ((d_sq ** 2) <= (e_row * z_row + 1e-15)).all().item()
    )
    empirical_damp_ok = (stretching_s <= nu * enstrophy_z + 1e-12) and bool(
        (s_row <= nu * z_row + 1e-12).all().item()
    )
    small_ey_ok = ((c4 * energy_e * palinstrophy_y) <= (nu ** 4) + 1e-12) and bool(
        ((c4 * e_row * d_sq) <= (nu ** 4) + 1e-12).all().item()
    )
    absorption_ok = bool(poincare_ok and small_ey_ok and empirical_damp_ok)
    damp_scale = 1.0
    if stretching_s > nu * max(enstrophy_z, 1e-12):
        ratio = (nu * max(enstrophy_z, 1e-12)) / max(stretching_s, 1e-12)
        damp_scale = max(0.25, min(1.0, ratio))

    return Laminar3DVorticityReport(
        enstrophy_z=enstrophy_z,
        stretching_s=stretching_s,
        palinstrophy_y=palinstrophy_y,
        viscous_nu=nu,
        c4_const=c4,
        energy_e=energy_e,
        viscous_absorption_ok=absorption_ok,
        lamb_norm_sq=float(x_val.mean().item()),
        beltrami_defect_sq=float(x_val.abs().mean().item()),
        lamb_ellipse_residual=ellipse_res,
        krylov_chirality_bound_ok=krylov_ok,
        recommended_damp_scale=damp_scale,
    )
