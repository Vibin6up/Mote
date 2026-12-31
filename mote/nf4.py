# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Cross-platform uint32 lane-interleaved NF4 codec & BF16 two-timescale awake plasticity overlay."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

# IEEE-754 float16 minimum positive normal (2^-14): prevents underflow to exact 0.0 during packing
# and preserves exact exponent-1 halving in bud_nf4_zero_shock.
FP16_MIN_NORMAL: float = 6.103515625e-5

# Standard 16-entry NormalFloat4 (Dettmers et al., 2023) quantile codebook; index 7 is exact 0.0.
NF4_LUT16_LIST: Tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)


def nf4_lut16_tensor(device: torch.device | str = "cpu") -> Tensor:
    return torch.tensor(NF4_LUT16_LIST, dtype=torch.float32, device=device)


def _quantize_to_nf4_indices(
    normed: Tensor,
    lut: Tensor,
    stochastic_round: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Quantize normalized tensor in [-1, 1] to 4-bit NF4 indices [0, 15]."""
    x = torch.clamp(normed.float(), min=-1.0, max=1.0)
    if not stochastic_round:
        dists = (x.unsqueeze(-1) - lut).abs()
        return dists.argmin(dim=-1).to(torch.int32)

    idx_hi = torch.searchsorted(lut, x).clamp(min=1, max=15)
    idx_lo = idx_hi - 1
    lo_val = lut[idx_lo]
    hi_val = lut[idx_hi]
    denom = (hi_val - lo_val).clamp_min(1e-8)
    prob_hi = ((x - lo_val) / denom).clamp(0.0, 1.0)
    u = torch.rand(x.shape, device=x.device, dtype=torch.float32, generator=generator)
    return torch.where(u < prob_hi, idx_hi, idx_lo).to(torch.int32)


def pack_nf4_uint32(
    weights: Tensor,
    group_size: int = 32,
    stochastic_round: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor]:
    """Pack a float tensor into lane-interleaved uint32-compatible int32 NF4 words + fp16 scales."""
    if group_size <= 0 or group_size % 8 != 0:
        raise ValueError("group_size must be a positive multiple of 8.")
    flat = weights.detach().float().reshape(-1)
    if flat.numel() % group_size != 0:
        raise ValueError(f"Element count {flat.numel()} must be divisible by group_size={group_size}.")

    n_groups = flat.numel() // group_size
    grouped = flat.view(n_groups, group_size)
    absmax = grouped.abs().amax(dim=-1, keepdim=True)
    scales_fp16 = absmax.squeeze(-1).clamp_min(FP16_MIN_NORMAL).to(torch.float16)
    safe_scales = scales_fp16.float().unsqueeze(-1)

    lut = nf4_lut16_tensor(weights.device)
    idx = _quantize_to_nf4_indices(
        grouped / safe_scales,
        lut,
        stochastic_round=stochastic_round,
        generator=generator,
    )
    idx_8 = idx.view(-1, 8)
    packed = torch.zeros((idx_8.shape[0],), dtype=torch.int32, device=weights.device)
    for k in range(8):
        packed = packed | ((idx_8[:, k] & 0xF) << (4 * k))
    return packed, scales_fp16


def unpack_nf4_uint32(
    packed_u32: Tensor,
    scales_fp16: Tensor,
    orig_shape: Tuple[int, ...],
    group_size: int = 32,
) -> Tensor:
    """Unpack lane-interleaved uint32 NF4 words + fp16 group scales back to float32."""
    lut = nf4_lut16_tensor(packed_u32.device)
    words = packed_u32.reshape(-1)
    cols = []
    for k in range(8):
        nib = (words >> (4 * k)) & 0xF
        cols.append(lut[nib.long()])
    vals = torch.stack(cols, dim=-1).reshape(-1)
    n_groups = vals.numel() // group_size
    grouped = vals.view(n_groups, group_size) * scales_fp16.float().reshape(n_groups, 1)
    return grouped.reshape(orig_shape)


def pack_mote_taps_nf4_u32(
    weights_c_s_t: Tensor,
    stochastic_round: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Tuple[Tensor, Tensor]:
    """Pack per-Mote intra-column chord weights `(C, 256, 6)` into `(C, 256)` int32 words
    and `(C, 8)` fp16 per-warp scales (clamped to FP16_MIN_NORMAL to prevent 0.0 underflow).
    """
    if weights_c_s_t.dim() != 3 or weights_c_s_t.shape[1] != 256 or weights_c_s_t.shape[2] != 6:
        raise ValueError(f"Expected (C, 256, 6), got {tuple(weights_c_s_t.shape)}.")
    c_count = weights_c_s_t.shape[0]
    warped = weights_c_s_t.detach().float().view(c_count, 8, 32, 6)
    absmax = warped.abs().amax(dim=(2, 3))
    scales_fp16 = absmax.clamp_min(FP16_MIN_NORMAL).to(torch.float16)
    safe_scales = scales_fp16.float().view(c_count, 8, 1, 1)

    lut = nf4_lut16_tensor(weights_c_s_t.device)
    idx = _quantize_to_nf4_indices(
        warped / safe_scales,
        lut,
        stochastic_round=stochastic_round,
        generator=generator,
    ).view(c_count, 256, 6)

    packed = torch.zeros((c_count, 256), dtype=torch.int32, device=weights_c_s_t.device)
    for k in range(6):
        packed = packed | ((idx[:, :, k] & 0xF) << (4 * k))
    return packed, scales_fp16


def unpack_mote_taps_nf4_u32(packed_c_s: Tensor, scales_c_8: Tensor) -> Tensor:
    """Unpack `(C, 256)` packed NF4 tap words + `(C, 8)` fp16 warp scales -> `(C, 256, 6)` fp32."""
    c_count = packed_c_s.shape[0]
    lut = nf4_lut16_tensor(packed_c_s.device)
    taps = []
    for k in range(6):
        nib = (packed_c_s >> (4 * k)) & 0xF
        taps.append(lut[nib.long()])
    raw = torch.stack(taps, dim=-1).view(c_count, 8, 32, 6)
    return (raw * scales_c_8.float().view(c_count, 8, 1, 1)).view(c_count, 256, 6)


def bud_nf4_zero_shock(
    packed_u32: Tensor,
    scales_fp16: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact zero-quantization-shock NF4 mitotic budding: clone nibbles, halve fp16 scales."""
    half_s = (scales_fp16.float() * 0.5).to(torch.float16)
    return packed_u32.clone(), packed_u32.clone(), half_s, half_s.clone()


def affine_shift_stretch_commutator(
    x: Tensor,
    stretch_p: float | Tensor,
    shift_b: float | Tensor,
) -> Tensor:
    """Affine ax+b shift-stretch plasticity commutator: p*(x + b) - (p*x + b) = (p - 1)*b.

    Vanishes identically on pure commuting shifts (p == 1) and flat zero-shift signals (b == 0),
    rejecting stationary noise before burning BF16 fast-weight ATP.
    """
    return stretch_p * (x + shift_b) - (stretch_p * x + shift_b)


def philox_2x32_uniform(
    shape: Tuple[int, ...] | torch.Size,
    *,
    device: torch.device | str = "cpu",
    step_seed: int = 0,
    key: int = 0x9E3779B9,
    rounds: int = 7,
) -> Tensor:
    """Stateless counter-based Philox-style integer hash generating uniform floats in `[0, 1)`.

    Fully reproducible from `(element_index, step_seed, key)` with zero RNG state mutation.
    """
    n = 1
    for s in shape:
        n *= int(s)
    if n == 0:
        return torch.empty(shape, dtype=torch.float32, device=device)
    ctr = torch.arange(n, dtype=torch.int64, device=device)
    k = int(key) & 0xFFFFFFFF
    lo = (ctr + (int(step_seed) & 0xFFFFFFFF)) & 0xFFFFFFFF
    hi = ((ctr >> 32) ^ (int(step_seed) >> 32) ^ k) & 0xFFFFFFFF
    mul_c = 0xD2511F53
    weyl = 0x9E3779B9
    rk = k
    for _ in range(max(1, int(rounds))):
        # Split mul_c = 0xD2511F53 into 16-bit halves to avoid signed int64 overflow (C++ UB).
        prod_lo = lo * 0x1F53
        prod_hi_mid = lo * 0xD251
        p_lo = (prod_lo + ((prod_hi_mid & 0xFFFF) << 16)) & 0xFFFFFFFF
        carry = (prod_lo + ((prod_hi_mid & 0xFFFF) << 16)) >> 32
        p_hi = ((prod_hi_mid >> 16) + carry) & 0xFFFFFFFF
        lo = (p_hi ^ hi ^ rk) & 0xFFFFFFFF
        hi = p_lo
        rk = (rk + weyl) & 0xFFFFFFFF
    # Map top 24 bits strictly into [0, 1) with exact uniform dyadic spacing 2^-24.
    u24 = (lo >> 8) & 0xFFFFFF
    return (u24.to(torch.float32) * (1.0 / 16_777_216.0)).reshape(shape)


_BF16_MAX: float = 3.38953139e38


def bf16_philox_stochastic_round(
    x_fp32: Tensor,
    *,
    step_seed: int = 0,
    key: int = 0x9E3779B9,
) -> Tensor:
    """Unbiased Philox stochastic rounding from FP32 to BF16 using exact `nextafter` bracketing.

    Preserves exact expectation `E[SR(x)] == x` across positive, negative, zero, subnormal,
    and power-of-two exponent boundaries while keeping finite inputs strictly finite.
    """
    x_raw = x_fp32.float()
    is_fin = torch.isfinite(x_raw)
    x = torch.clamp(x_raw, min=-_BF16_MAX, max=_BF16_MAX)
    b_near = x.to(torch.bfloat16)
    b_near_f = b_near.float()
    neg_inf_bf = torch.full_like(b_near, float("-inf"))
    pos_inf_bf = torch.full_like(b_near, float("inf"))
    b_lo_bf = torch.where(b_near_f > x, torch.nextafter(b_near, neg_inf_bf), b_near)
    b_hi_bf = torch.where(b_near_f < x, torch.nextafter(b_near, pos_inf_bf), b_near)
    b_lo = b_lo_bf.float()
    b_hi = b_hi_bf.float()
    span = b_hi - b_lo
    safe_span = torch.where(span > 0.0, span, torch.ones_like(span))
    prob_hi = torch.where(span > 0.0, ((x - b_lo) / safe_span).clamp(0.0, 1.0), torch.zeros_like(x))
    u = philox_2x32_uniform(x.shape, device=x.device, step_seed=step_seed, key=key)
    out = torch.where(u < prob_hi, b_hi_bf, b_lo_bf)
    return torch.where(is_fin, out, x_raw.to(torch.bfloat16))


def bf16_stochastic_add_(
    w_bf16: Tensor,
    delta_fp32: Tensor,
    *,
    step_seed: int = 0,
    key: int = 0x9E3779B9,
) -> Tensor:
    """In-place unbiased Philox stochastic-rounded BF16 weight update `w <- SR_BF16(w + delta)`."""
    if w_bf16.dtype != torch.bfloat16:
        raise ValueError(f"Expected bfloat16 tensor, got {w_bf16.dtype}.")
    updated = bf16_philox_stochastic_round(w_bf16.float() + delta_fp32.float(), step_seed=step_seed, key=key)
    w_bf16.copy_(updated)
    return w_bf16


class AwakePlasticityOverlay:
    """Two-timescale sparse BF16 fast-weight & eligibility overlay over awake Motes."""

    def __init__(
        self,
        max_awake: int = 10_000,
        n_spinors: int = 256,
        chord_taps: int = 6,
        device: torch.device | str = "cpu",
    ) -> None:
        self.max_awake = int(max_awake)
        self.n_spinors = int(n_spinors)
        self.chord_taps = int(chord_taps)
        self.device = torch.device(device)
        # Exact 3,072 B/Mote for (256, 6) BF16 fast weights (~30 MiB at 10,000 awake Motes)
        self.delta_w_bf16 = torch.zeros(
            (self.max_awake, self.n_spinors, self.chord_taps),
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.elig_bf16 = torch.zeros_like(self.delta_w_bf16)
        self._sr_step: int = 0

    @property
    def delta_bytes_per_mote(self) -> int:
        return self.n_spinors * self.chord_taps * 2

    def saturation_fraction(self, ref_scale: float = 0.25) -> float:
        """Mean tanh(||DeltaW_s||_F / ref_scale) proxy for physical `synaptic_thirst`."""
        norms = self.delta_w_bf16.float().flatten(1).norm(dim=-1)
        nz = norms > 0
        if not bool(nz.any().item()):
            return 0.0
        return float(torch.tanh(norms[nz] / max(1e-6, ref_scale)).mean().item())

    def three_factor_step(
        self,
        awake_slots: Tensor,
        pre_post_corr: Tensor,
        mod_gain: float | Tensor,
        gate_vip_sst: float | Tensor = 1.0,
        elig_decay: float = 0.85,
        lr: float = 1.0,
        stochastic_round_bf16: bool = False,
        sr_seed: Optional[int] = None,
    ) -> None:
        """Update eligibility trace and apply VIP/SST-gated three-factor BF16 delta.

        Uses `new_elig` (supporting single-shot BTSP events where `prev_elig == 0`) and
        `index_add_` so duplicate awake slots accumulate cleanly without dropped updates.
        """
        valid = awake_slots >= 0
        if not bool(valid.any().item()):
            return
        if stochastic_round_bf16:
            if sr_seed is None:
                eff_seed = self._sr_step
                self._sr_step += 2
            else:
                eff_seed = int(sr_seed)
        else:
            eff_seed = 0
        slots = awake_slots[valid].long()
        if int(slots.max().item()) >= self.max_awake:
            raise IndexError(f"awake_slot out of range: max={int(slots.max().item())} >= {self.max_awake}")
        corr = pre_post_corr[valid].float()

        # Gather ONLY unique active slots (eliminates upcasting all max_awake BF16 slots!)
        uniq_slots, inv = torch.unique(slots, return_inverse=True)
        elig_sub = self.elig_bf16[uniq_slots].float()
        elig_sub = elig_decay * elig_sub
        elig_sub.index_add_(0, inv, corr)
        self.elig_bf16[uniq_slots] = (
            bf16_philox_stochastic_round(elig_sub, step_seed=eff_seed)
            if stochastic_round_bf16
            else elig_sub.to(torch.bfloat16)
        )

        new_elig = elig_sub[inv]
        if isinstance(mod_gain, Tensor):
            mg = mod_gain[valid].float().view(-1, 1, 1)
        else:
            mg = float(mod_gain)
        if isinstance(gate_vip_sst, Tensor):
            gv = gate_vip_sst[valid].float().view(-1, 1, 1)
        else:
            gv = float(gate_vip_sst)

        delta_upd = (lr * mg * gv) * new_elig
        dw_sub = self.delta_w_bf16[uniq_slots].float()
        dw_sub.index_add_(0, inv, delta_upd)
        self.delta_w_bf16[uniq_slots] = (
            bf16_philox_stochastic_round(dw_sub, step_seed=eff_seed + 1)
            if stochastic_round_bf16
            else dw_sub.to(torch.bfloat16)
        )

    def three_factor_step_shift_stretch_gated(
        self,
        awake_slots: Tensor,
        pre_post_corr: Tensor,
        mod_gain: float | Tensor,
        *,
        stretch_p: float = 1.0,
        shift_b: float | Tensor = 0.0,
        comm_threshold: float = 1e-4,
        gate_vip_sst: float | Tensor = 1.0,
        elig_decay: float = 0.85,
        lr: float = 1.0,
        stochastic_round_bf16: bool = False,
        sr_seed: Optional[int] = None,
    ) -> Dict[str, object]:
        """Gate BF16 awake fast-weight plasticity by the affine shift-stretch commutator defect.

        Rejects flat stationary or pure commuting phase-shift noise (0 BF16 mutation, 0 ATP burn)
        when ||(S_p T_b - T_b S_p) x|| <= comm_threshold.
        """
        comm_defect = affine_shift_stretch_commutator(
            torch.zeros(1, dtype=torch.float32, device=self.device),
            float(stretch_p),
            torch.as_tensor(shift_b, dtype=torch.float32, device=self.device),
        )
        comm_mag = float(comm_defect.abs().mean().item())
        thr = max(1e-8, float(comm_threshold))
        if comm_mag <= thr:
            return {"applied": False, "comm_mag": comm_mag, "effective_gate": 0.0}
        scale_g = min(1.0, comm_mag / thr)
        eff_gate = gate_vip_sst * scale_g
        self.three_factor_step(
            awake_slots=awake_slots,
            pre_post_corr=pre_post_corr,
            mod_gain=mod_gain,
            gate_vip_sst=eff_gate,
            elig_decay=elig_decay,
            lr=lr,
            stochastic_round_bf16=stochastic_round_bf16,
            sr_seed=sr_seed,
        )
        return {"applied": True, "comm_mag": comm_mag, "effective_gate": scale_g}

    def consolidate_slot_to_nf4(
        self,
        col_id: int,
        awake_slot: int,
        packed_c_s: Tensor,
        scales_c_8: Tensor,
        *,
        nullspace_projector: Optional[Tensor] = None,
        stochastic_round: bool = True,
        generator: Optional[torch.Generator] = None,
        preserve_high_byte: bool = False,
    ) -> float:
        """Fold an awake slot's BF16 fast-weight delta back into NF4 with zero drift when delta == 0."""
        if not (0 <= awake_slot < self.max_awake):
            raise IndexError(f"awake_slot {awake_slot} out of range [0, {self.max_awake}).")
        delta = self.delta_w_bf16[awake_slot].float()
        delta_norm = float(delta.norm().item())
        if delta_norm <= 1e-12:
            self.elig_bf16[awake_slot].zero_()
            return 0.0
        if nullspace_projector is not None:
            delta = nullspace_projector.to(delta.device, dtype=torch.float32) @ delta
        base = unpack_mote_taps_nf4_u32(
            packed_c_s[col_id : col_id + 1],
            scales_c_8[col_id : col_id + 1],
        )[0]
        merged = (base + delta).unsqueeze(0)
        new_packed, new_scales = pack_mote_taps_nf4_u32(
            merged,
            stochastic_round=stochastic_round,
            generator=generator,
        )
        # Preserve upper 8 bits (d_omega on v2_post_fp32 tiles) when requested.
        old_row = packed_c_s[col_id]
        new_row = ((new_packed[0] & 0xFFFFFF) | (old_row & ~0xFFFFFF)) if preserve_high_byte else new_packed[0]
        # Keep untouched warps bit-identical (zero absmax scale shrink or requantization drift).
        warp_dirty = delta.view(8, 32, 6).abs().amax(dim=(1, 2)) > 1e-12
        if not bool(warp_dirty.all().item()):
            old_p = old_row.view(8, 32)
            new_p = new_row.view(8, 32)
            out_p = torch.where(warp_dirty.unsqueeze(1), new_p, old_p).reshape(256)
            out_s = torch.where(warp_dirty, new_scales[0], scales_c_8[col_id])
            packed_c_s[col_id] = out_p
            scales_c_8[col_id] = out_s
        else:
            packed_c_s[col_id] = new_row
            scales_c_8[col_id] = new_scales[0]
        self.delta_w_bf16[awake_slot].zero_()
        self.elig_bf16[awake_slot].zero_()
        return delta_norm


# ---------------------------------------------------------------------------
# QCPF v1.5.0 / v2.0.0 Genomic-Ternary (768 B/Mote = 3.0 B/n) codec helpers
# ---------------------------------------------------------------------------

# 8-entry symmetric Lloyd-Max NormalFloat3 codebook (3 bits/component -> 4 x NF3 = 12 bits/spinor)
NF3_LUT8_LIST: Tuple[float, ...] = (
    -1.0,
    -0.58,
    -0.28,
    -0.09,
    0.09,
    0.28,
    0.58,
    1.0,
)

_POW3_6: Tuple[int, ...] = (1, 3, 9, 27, 81, 243)


def nf3_lut8_tensor(device: torch.device | str = "cpu") -> Tensor:
    return torch.tensor(NF3_LUT8_LIST, dtype=torch.float32, device=device)


def ternary_deadzone_snap(delta: Tensor, tau: Tensor | float) -> Tensor:
    """Odd-antisymmetric ternary dead-zone snap mapping R -> {-1, 0, +1} (`int8`).

    - `delta >=  tau` -> `+1`
    - `delta <= -tau` -> `-1`
    - `|delta| < tau` -> `0` (sparse silent consolidation)
    Satisfies `snap(-d) == -snap(d)` identically for all `tau > 0`.
    """
    d = delta.detach().float()
    t = torch.as_tensor(tau, dtype=torch.float32, device=d.device)
    if not bool((t > 0.0).all().item()):
        raise ValueError("ternary_deadzone_snap threshold tau must be strictly positive and finite.")
    out = torch.zeros(d.shape, dtype=torch.int8, device=d.device)
    out = torch.where(d >= t, torch.ones_like(out), out)
    out = torch.where(d <= -t, -torch.ones_like(out), out)
    return out


def pack_base3_6tap_10bit(ternary_bx256x6: Tensor) -> Tensor:
    """Losslessly pack `(B, 256, 6)` ternary taps `{-1, 0, +1}` into `(B, 320)` `uint8`.

    Uses exact base-3 encoding (`3^6 = 729 < 1,024 = 2^10`) packing 4 x 10-bit codes into
    5 bytes across 64 groups (`64 * 5 = 320 B/Mote`, zero wasted code space).
    """
    t = ternary_bx256x6.detach().cpu().to(torch.int64)
    if t.dim() != 3 or int(t.shape[1]) != 256 or int(t.shape[2]) != 6:
        raise ValueError(f"Expected (B, 256, 6) ternary tensor, got {tuple(t.shape)}.")
    b = int(t.shape[0])
    if b == 0:
        return torch.empty((0, 320), dtype=torch.uint8)
    if bool(((t < -1) | (t > 1)).any().item()):
        raise ValueError("Ternary taps must lie strictly in {-1, 0, +1}.")
    digits = t + 1  # {0, 1, 2}
    pows = torch.tensor(_POW3_6, dtype=torch.int64)
    codes = (digits * pows.view(1, 1, 6)).sum(dim=-1)  # (B, 256) in [0, 728]
    c4 = codes.view(b, 64, 4)
    c0, c1, c2, c3 = c4[:, :, 0], c4[:, :, 1], c4[:, :, 2], c4[:, :, 3]
    out = torch.empty((b, 320), dtype=torch.uint8)
    out[:, 0::5] = (c0 & 0xFF).to(torch.uint8)
    out[:, 1::5] = (((c0 >> 8) & 0x03) | ((c1 & 0x3F) << 2)).to(torch.uint8)
    out[:, 2::5] = (((c1 >> 6) & 0x0F) | ((c2 & 0x0F) << 4)).to(torch.uint8)
    out[:, 3::5] = (((c2 >> 4) & 0x3F) | ((c3 & 0x03) << 6)).to(torch.uint8)
    out[:, 4::5] = ((c3 >> 2) & 0xFF).to(torch.uint8)
    return out


def unpack_base3_6tap_10bit(packed_bx320_u8: Tensor) -> Tensor:
    """Losslessly unpack `(B, 320)` `uint8` base-3 10-bit codes -> `(B, 256, 6)` `int8`."""
    raw = packed_bx320_u8.detach().cpu().contiguous()
    if raw.dim() != 2 or int(raw.shape[1]) != 320:
        raise ValueError(f"Expected (B, 320) uint8 tensor, got {tuple(raw.shape)}.")
    b = int(raw.shape[0])
    if b == 0:
        return torch.empty((0, 256, 6), dtype=torch.int8)
    b0 = raw[:, 0::5].to(torch.int64)
    b1 = raw[:, 1::5].to(torch.int64)
    b2 = raw[:, 2::5].to(torch.int64)
    b3 = raw[:, 3::5].to(torch.int64)
    b4 = raw[:, 4::5].to(torch.int64)
    c0 = b0 | ((b1 & 0x03) << 8)
    c1 = ((b1 >> 2) & 0x3F) | ((b2 & 0x0F) << 6)
    c2 = ((b2 >> 4) & 0x0F) | ((b3 & 0x3F) << 4)
    c3 = ((b3 >> 6) & 0x03) | (b4 << 2)
    codes = torch.stack((c0, c1, c2, c3), dim=-1).reshape(b, 256)
    if bool((codes >= 729).any().item()):
        raise ValueError("Invalid base-3 10-bit code >= 729 encountered during unpack.")
    pows = torch.tensor(_POW3_6, dtype=torch.int64).view(1, 1, 6)
    digits = (codes.unsqueeze(-1) // pows) % 3
    return (digits - 1).to(torch.int8)


def pack_spinors_nf3_384b(psi_bx256x4: Tensor) -> Tuple[Tensor, Tensor]:
    """Pack `(B, 256, 4)` spinors into `(B, 384)` `uint8` (`4 x NF3` = `12 bits/n`) + `(B, 8)` `FP16` scales."""
    if psi_bx256x4.dim() != 3 or int(psi_bx256x4.shape[1]) != 256 or int(psi_bx256x4.shape[2]) != 4:
        raise ValueError(f"Expected (B, 256, 4) spinor tensor, got {tuple(psi_bx256x4.shape)}.")
    psi_f = psi_bx256x4.detach().float().cpu()
    b = int(psi_f.shape[0])
    if b == 0:
        return torch.empty((0, 384), dtype=torch.uint8), torch.empty((0, 8), dtype=torch.float16)
    lut = nf3_lut8_tensor("cpu")
    grp = psi_f.view(b, 8, 32, 4)
    scales_fp16 = grp.abs().amax(dim=(2, 3)).clamp_min(FP16_MIN_NORMAL).to(torch.float16)
    safe_sc = scales_fp16.float().view(b, 8, 1, 1)
    normed = torch.clamp(grp / safe_sc, -1.0, 1.0)
    idx = (normed.unsqueeze(-1) - lut).abs().argmin(dim=-1).to(torch.int32).reshape(b, 128, 8)
    # Pack 8 x 3-bit indices (24 bits) into 3 bytes (128 * 3 = 384 B).
    i0, i1, i2, i3 = idx[:, :, 0], idx[:, :, 1], idx[:, :, 2], idx[:, :, 3]
    i4, i5, i6, i7 = idx[:, :, 4], idx[:, :, 5], idx[:, :, 6], idx[:, :, 7]
    out = torch.empty((b, 384), dtype=torch.uint8)
    out[:, 0::3] = (i0 | (i1 << 3) | ((i2 & 0x03) << 6)).to(torch.uint8)
    out[:, 1::3] = (((i2 >> 2) & 0x01) | (i3 << 1) | (i4 << 4) | ((i5 & 0x01) << 7)).to(torch.uint8)
    out[:, 2::3] = (((i5 >> 1) & 0x03) | (i6 << 2) | (i7 << 5)).to(torch.uint8)
    return out, scales_fp16


def unpack_spinors_nf3_384b(packed_bx384_u8: Tensor, psi_scales_bx8_fp16: Tensor) -> Tensor:
    """Unpack `(B, 384)` `uint8` `4 x NF3` spinors + `(B, 8)` `FP16` scales -> `(B, 256, 4)` `float32`."""
    raw = packed_bx384_u8.detach().cpu().contiguous()
    if raw.dim() != 2 or int(raw.shape[1]) != 384:
        raise ValueError(f"Expected (B, 384) uint8 tensor, got {tuple(raw.shape)}.")
    b = int(raw.shape[0])
    if b == 0:
        return torch.empty((0, 256, 4), dtype=torch.float32)
    lut = nf3_lut8_tensor("cpu")
    b0 = raw[:, 0::3].to(torch.int32)
    b1 = raw[:, 1::3].to(torch.int32)
    b2 = raw[:, 2::3].to(torch.int32)
    i0 = b0 & 0x07
    i1 = (b0 >> 3) & 0x07
    i2 = ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2)
    i3 = (b1 >> 1) & 0x07
    i4 = (b1 >> 4) & 0x07
    i5 = ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1)
    i6 = (b2 >> 2) & 0x07
    i7 = (b2 >> 5) & 0x07
    idx = torch.stack((i0, i1, i2, i3, i4, i5, i6, i7), dim=-1).reshape(b, 8, 32, 4).long()
    sc = psi_scales_bx8_fp16.detach().cpu().float().reshape(b, 8, 1, 1)
    return (lut[idx] * sc).reshape(b, 256, 4)


def _base_laminar_taps_cpu() -> Tensor:
    """Canonical (256, 6) laminar microcircuit NF4 base weights (exact match to column_engine default)."""
    lut = nf4_lut16_tensor("cpu")
    w = torch.zeros((256, 6), dtype=torch.float32)
    for tid in range(256):
        warp = tid >> 5
        nibs = [7, 7, 7, 7, 7, 7]
        if warp <= 5:
            nibs[0] = 9
            nibs[1] = 9
        if warp in (2, 3, 4, 5):
            nibs[4] = 13
        if warp in (0, 1):
            nibs[5] = 10
        for k in range(6):
            w[tid, k] = lut[nibs[k]] * 0.25
    return w


_BASE_LAMINAR_TAPS_CPU: Tensor = _base_laminar_taps_cpu()
_W_DNA_PRIOR_CACHE: Dict[Tuple[int, int, int], Tensor] = {}


def genomic_w_dna_prior(
    area_id: Tensor | int,
    archetype: Tensor | int,
    *,
    device: torch.device | str = "cpu",
    genome_key: int = 0x51A7BEEF,
) -> Tensor:
    """Deterministic zero-byte (`0 B`) Philox genomic bottleneck prior `w_DNA`.

    Returns `(256, 6)` float32 for scalar `int` inputs or `(B, 256, 6)` for 1-D batched
    `area_id` / `archetype` tensors. Applies the strictly causal feedforward mask for
    `archetype == 2` (cerebellar microzone). Identical across runs and hardware nodes.
    """
    is_scalar = isinstance(area_id, int) and isinstance(archetype, int)
    if is_scalar:
        a_t = torch.tensor([int(area_id) & 63], dtype=torch.int64)
        ar_t = torch.tensor([int(archetype) & 3], dtype=torch.int64)
    else:
        a_t = torch.as_tensor(area_id, dtype=torch.int64).detach().cpu().reshape(-1) & 63
        ar_t = torch.as_tensor(archetype, dtype=torch.int64).detach().cpu().reshape(-1) & 3
        if int(a_t.numel()) != int(ar_t.numel()):
            raise ValueError(f"area_id length {a_t.numel()} != archetype length {ar_t.numel()}.")
    b = int(a_t.numel())
    if b == 0:
        return torch.empty((0, 256, 6), dtype=torch.float32, device=device)

    gk = int(genome_key) & 0xFFFFFFFF
    dev = torch.device(device)
    out = torch.empty((b, 256, 6), dtype=torch.float32, device=dev)
    a_list = a_t.tolist()
    ar_list = ar_t.tolist()
    offsets = (-1, 1, -3, 3, -32, 32)
    tid = torch.arange(256, device="cpu")
    for i in range(b):
        ai, ari = int(a_list[i]), int(ar_list[i])
        ck = (gk, ai, ari)
        w_cpu = _W_DNA_PRIOR_CACHE.get(ck)
        if w_cpu is None:
            seed = (ai * 131 + ari * 17) & 0xFFFFFFFF
            u = philox_2x32_uniform((256, 6), device="cpu", step_seed=seed, key=gk)
            w_cpu = _BASE_LAMINAR_TAPS_CPU * (0.75 + 0.50 * u)
            if ari == 2:
                w_cpu = w_cpu.clone()
                for k, off in enumerate(offsets):
                    if k in (1, 3, 5):
                        w_cpu[:, k] = 0.0
                    else:
                        w_cpu[(tid + off) < 0, k] = 0.0
            if len(_W_DNA_PRIOR_CACHE) >= 512:
                _W_DNA_PRIOR_CACHE.clear()
            _W_DNA_PRIOR_CACHE[ck] = w_cpu
        out[i] = w_cpu if dev.type == "cpu" else w_cpu.to(dev)
    return out[0] if is_scalar else out
