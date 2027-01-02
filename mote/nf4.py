# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Cross-platform uint32 lane-interleaved NF4 codec & BF16 two-timescale awake plasticity overlay."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

# IEEE-754 float16 minimum positive normal (2^-14) and maximum finite (65504.0):
# prevents underflow to exact 0.0 and overflow to +Inf -> 0 * Inf = NaN during packing.
FP16_MIN_NORMAL: float = 6.103515625e-5
FP16_MAX_FINITE: float = 65504.0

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

# ULP-exact IEEE-754 float32 thresholds for `torch.bucketize(x, thr, right=False)`:
# matches `(x.unsqueeze(-1) - NF4_LUT16).abs().argmin(dim=-1)` with 0 mismatches across [-1, 1].
NF4_MIDPOINTS_15: Tuple[float, ...] = (
    -0.8480964303016663,
    -0.6106329560279846,
    -0.4599952697753906,
    -0.33967944979667664,
    -0.23460741341114044,
    -0.13791173696517944,
    -0.045525018125772476,
    0.03979014977812767,
    0.120255246758461,
    0.2035212516784668,
    0.2920137643814087,
    0.3893125355243683,
    0.5016633868217468,
    0.6427869200706482,
    0.8614783883094788,
)

_NF4_LUT16_CACHE: Dict[Tuple[str, Optional[int]], Tensor] = {}
_NF4_MID15_CACHE: Dict[Tuple[str, Optional[int]], Tensor] = {}
_NF4_SHIFTS6_CACHE: Dict[Tuple[str, Optional[int]], Tensor] = {}


def _nf4_shifts6_tensor(device: torch.device | str = "cpu") -> Tensor:
    dk = _dev_key(device)
    t = _NF4_SHIFTS6_CACHE.get(dk)
    if t is None:
        t = torch.tensor((0, 4, 8, 12, 16, 20), dtype=torch.int32, device=device)
        _NF4_SHIFTS6_CACHE[dk] = t
    return t


def _dev_key(device: torch.device | str) -> Tuple[str, Optional[int]]:
    d = torch.device(device)
    return (d.type, d.index)


def nf4_lut16_tensor(device: torch.device | str = "cpu") -> Tensor:
    dk = _dev_key(device)
    t = _NF4_LUT16_CACHE.get(dk)
    if t is None:
        t = torch.tensor(NF4_LUT16_LIST, dtype=torch.float32, device=device)
        _NF4_LUT16_CACHE[dk] = t
    return t


def _nf4_mid15_tensor(device: torch.device | str = "cpu") -> Tensor:
    dk = _dev_key(device)
    t = _NF4_MID15_CACHE.get(dk)
    if t is None:
        t = torch.tensor(NF4_MIDPOINTS_15, dtype=torch.float32, device=device)
        _NF4_MID15_CACHE[dk] = t
    return t


def _quantize_to_nf4_indices(
    normed: Tensor,
    lut: Tensor,
    stochastic_round: bool = False,
    generator: Optional[torch.Generator] = None,
) -> Tensor:
    """Quantize normalized tensor in [-1, 1] to 4-bit NF4 indices [0, 15] (zero 5D broadcast)."""
    x = torch.clamp(torch.nan_to_num(normed.float(), nan=0.0, posinf=1.0, neginf=-1.0), min=-1.0, max=1.0)
    if not stochastic_round:
        thr = _nf4_mid15_tensor(x.device)
        idx = torch.bucketize(x, thr, right=False).to(torch.int32)
        return torch.where(torch.isnan(normed), torch.zeros_like(idx), idx)

    idx_hi = torch.searchsorted(lut, x).clamp(min=1, max=15)
    idx_lo = idx_hi - 1
    lo_val = lut[idx_lo]
    hi_val = lut[idx_hi]
    denom = (hi_val - lo_val).clamp_min(1e-8)
    prob_hi = ((x - lo_val) / denom).clamp(0.0, 1.0)
    u = torch.rand(x.shape, device=x.device, dtype=torch.float32, generator=generator)
    res = torch.where(u < prob_hi, idx_hi, idx_lo).to(torch.int32)
    return torch.where(torch.isfinite(normed), res, torch.zeros_like(res))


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
    grouped = torch.nan_to_num(flat.view(n_groups, group_size), nan=0.0, posinf=FP16_MAX_FINITE, neginf=-FP16_MAX_FINITE)
    absmax = grouped.abs().amax(dim=-1, keepdim=True)
    scales_fp16 = absmax.squeeze(-1).clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_FINITE).to(torch.float16)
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
    grouped = vals.view(n_groups, group_size) * scales_fp16.to(device=packed_u32.device, dtype=torch.float32).reshape(n_groups, 1)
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
    warped = torch.nan_to_num(
        weights_c_s_t.detach().float().view(c_count, 8, 32, 6),
        nan=0.0,
        posinf=FP16_MAX_FINITE,
        neginf=-FP16_MAX_FINITE,
    )
    absmax = warped.abs().amax(dim=(2, 3))
    scales_fp16 = absmax.clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_FINITE).to(torch.float16)
    safe_scales = scales_fp16.float().view(c_count, 8, 1, 1)

    lut = nf4_lut16_tensor(weights_c_s_t.device)
    idx = _quantize_to_nf4_indices(
        warped / safe_scales,
        lut,
        stochastic_round=stochastic_round,
        generator=generator,
    ).view(c_count, 256, 6)

    packed = (
        (idx[:, :, 0] & 0xF)
        | ((idx[:, :, 1] & 0xF) << 4)
        | ((idx[:, :, 2] & 0xF) << 8)
        | ((idx[:, :, 3] & 0xF) << 12)
        | ((idx[:, :, 4] & 0xF) << 16)
        | ((idx[:, :, 5] & 0xF) << 20)
    )
    return packed, scales_fp16


def unpack_mote_taps_nf4_u32(packed_c_s: Tensor, scales_c_8: Tensor) -> Tensor:
    """Unpack `(C, 256)` packed NF4 tap words + `(C, 8)` fp16 warp scales -> `(C, 256, 6)` fp32."""
    c_count = packed_c_s.shape[0]
    lut = nf4_lut16_tensor(packed_c_s.device)
    shifts = _nf4_shifts6_tensor(packed_c_s.device)
    nibs = ((packed_c_s.unsqueeze(-1) >> shifts) & 0xF).long()
    raw = lut[nibs].view(c_count, 8, 32, 6)
    return (raw * scales_c_8.float().view(c_count, 8, 1, 1)).view(c_count, 256, 6)


def bud_nf4_zero_shock(
    packed_u32: Tensor,
    scales_fp16: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Exact zero-quantization-shock NF4 mitotic budding: clone nibbles, halve fp16 scales safely."""
    half_s = (scales_fp16.float() * 0.5).clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_FINITE).to(torch.float16)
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


def _sr_philox_uniform(
    shape: Tuple[int, ...] | torch.Size,
    *,
    device: torch.device,
    step_seed: int,
    key: int,
) -> Tensor:
    """Stateless deterministic uniform `[0, 1)` stream for stochastic rounding.

    Uses PyTorch's native fused CUDA Philox4x32-10 kernel on GPU (avoiding Python-loop
    launch overhead on large matrices) and `philox_2x32_uniform` on CPU.
    """
    if device.type == "cuda":
        seed64 = (((int(key) & 0xFFFFFFFF) << 32) | (int(step_seed) & 0xFFFFFFFF)) & 0x7FFFFFFFFFFFFFFF
        gen = torch.Generator(device=device)
        gen.manual_seed(seed64)
        return torch.rand(shape, dtype=torch.float32, device=device, generator=gen)
    return philox_2x32_uniform(shape, device=device, step_seed=step_seed, key=key)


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
    u = _sr_philox_uniform(x.shape, device=x.device, step_seed=step_seed, key=key)
    out = torch.where(u < prob_hi, b_hi_bf, b_lo_bf)
    return torch.where(is_fin, out, x_raw.to(torch.bfloat16))


_FP16_MAX: float = 65_504.0


def fp16_philox_stochastic_round(
    x_fp32: Tensor,
    *,
    step_seed: int = 0,
    key: int = 0x9E3779B9,
) -> Tensor:
    """Unbiased Philox stochastic rounding from FP32 to FP16 using exact `nextafter` bracketing.

    Preserves exact expectation `E[SR(x)] == x` across positive, negative, zero, subnormal,
    and power-of-two exponent boundaries while keeping finite inputs strictly finite.
    """
    x_raw = x_fp32.float()
    is_fin = torch.isfinite(x_raw)
    x = torch.clamp(x_raw, min=-_FP16_MAX, max=_FP16_MAX)
    h_near = x.to(torch.float16)
    h_near_f = h_near.float()
    neg_inf_h = torch.full_like(h_near, float("-inf"))
    pos_inf_h = torch.full_like(h_near, float("inf"))
    h_lo_h = torch.where(h_near_f > x, torch.nextafter(h_near, neg_inf_h), h_near)
    h_hi_h = torch.where(h_near_f < x, torch.nextafter(h_near, pos_inf_h), h_near)
    h_lo = h_lo_h.float()
    h_hi = h_hi_h.float()
    span = h_hi - h_lo
    safe_span = torch.where(span > 0.0, span, torch.ones_like(span))
    prob_hi = torch.where(span > 0.0, ((x - h_lo) / safe_span).clamp(0.0, 1.0), torch.zeros_like(x))
    u = _sr_philox_uniform(x.shape, device=x.device, step_seed=step_seed, key=key)
    out = torch.where(u < prob_hi, h_hi_h, h_lo_h)
    return torch.where(is_fin, out, x_raw.to(torch.float16))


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
        self.quant_residual_bf16 = torch.zeros_like(self.delta_w_bf16)
        self._sr_step: int = 0

    def reset_slot(self, awake_slot: int) -> None:
        """Clear fast weights, eligibility, and error-feedback residual for a reused awake slot."""
        s = int(awake_slot)
        if 0 <= s < self.max_awake:
            self.delta_w_bf16[s].zero_()
            self.elig_bf16[s].zero_()
            self.quant_residual_bf16[s].zero_()

    @property
    def delta_bytes_per_mote(self) -> int:
        return self.n_spinors * self.chord_taps * 2

    def saturation_fraction(self, ref_scale: float = 0.25) -> float:
        """Mean tanh(||DeltaW_s||_F / ref_scale) proxy for physical `synaptic_thirst` (zero FP32 full clone)."""
        norms = torch.linalg.vector_norm(self.delta_w_bf16, ord=2, dim=(1, 2), dtype=torch.float32)
        nz = norms > 0
        inv_ref = 1.0 / max(1e-6, float(ref_scale))
        th = torch.where(nz, torch.tanh(norms * inv_ref), torch.zeros_like(norms))
        stats = torch.stack([th.sum(), nz.to(torch.float32).sum()]).cpu()
        cnt = float(stats[1].item())
        return float(stats[0].item() / cnt) if cnt > 0.0 else 0.0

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
        *,
        validate_slots: bool = True,
        slots_are_unique: bool = False,
    ) -> None:
        """Update eligibility trace and apply VIP/SST-gated three-factor BF16 delta.

        Uses `new_elig` (supporting single-shot BTSP events where `prev_elig == 0`) and
        `index_add_` so duplicate awake slots accumulate cleanly without dropped updates.
        """
        if stochastic_round_bf16:
            if sr_seed is None:
                eff_seed = self._sr_step
                self._sr_step += 2
            else:
                eff_seed = int(sr_seed)
        else:
            eff_seed = 0

        if slots_are_unique and not validate_slots:
            slots = awake_slots.long()
            corr = pre_post_corr.float()
            elig_sub = elig_decay * self.elig_bf16[slots].float() + corr
            self.elig_bf16[slots] = (
                bf16_philox_stochastic_round(elig_sub, step_seed=eff_seed)
                if stochastic_round_bf16
                else elig_sub.to(torch.bfloat16)
            )
            if isinstance(mod_gain, Tensor):
                mg = mod_gain.to(device=self.device, dtype=torch.float32)
                mg = mg.view(-1, 1, 1) if mg.dim() > 0 else mg
            else:
                mg = float(mod_gain)
            if isinstance(gate_vip_sst, Tensor):
                gv = gate_vip_sst.to(device=self.device, dtype=torch.float32)
                gv = gv.view(-1, 1, 1) if gv.dim() > 0 else gv
            else:
                gv = float(gate_vip_sst)
            dw_sub = self.delta_w_bf16[slots].float() + (lr * mg * gv) * elig_sub
            self.delta_w_bf16[slots] = (
                bf16_philox_stochastic_round(dw_sub, step_seed=eff_seed + 1)
                if stochastic_round_bf16
                else dw_sub.to(torch.bfloat16)
            )
            return

        valid = awake_slots >= 0
        if validate_slots and not bool(valid.any().item()):
            return
        slots = awake_slots[valid].long()
        if validate_slots and int(slots.max().item()) >= self.max_awake:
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
            mg = mod_gain.to(device=self.device, dtype=torch.float32)
            mg = mg[valid].view(-1, 1, 1) if mg.dim() > 0 else float(mg.item())
        else:
            mg = float(mod_gain)
        if isinstance(gate_vip_sst, Tensor):
            gv = gate_vip_sst.to(device=self.device, dtype=torch.float32)
            gv = gv[valid].view(-1, 1, 1) if gv.dim() > 0 else float(gv.item())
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
        validate_slots: bool = True,
        slots_are_unique: bool = False,
    ) -> Dict[str, object]:
        """Gate BF16 awake fast-weight plasticity by the affine shift-stretch commutator defect.

        Rejects flat stationary or pure commuting phase-shift noise (0 BF16 mutation, 0 ATP burn)
        when ||(S_p T_b - T_b S_p) x|| <= comm_threshold.
        """
        if not isinstance(shift_b, Tensor) or shift_b.device.type == "cpu":
            sb_mag = float(shift_b.detach().abs().mean().item()) if isinstance(shift_b, Tensor) else abs(float(shift_b))
            comm_mag = abs(float(stretch_p) - 1.0) * sb_mag
        else:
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
            validate_slots=validate_slots,
            slots_are_unique=slots_are_unique,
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

# ULP-exact IEEE-754 float32 strict-greater-than thresholds for 7-compare NF3 quantization:
# matches `(x.unsqueeze(-1) - NF3_LUT8).abs().argmin(dim=-1)` with 0 mismatches across [-1, 1].
NF3_MIDPOINTS_7: Tuple[float, ...] = (
    -0.7900000214576721,
    -0.4300000071525574,
    -0.1850000023841858,
    3.725290298461914e-09,
    0.1850000023841858,
    0.429999977350235,
    0.7899999618530273,
)

# Module 25 (I8 zero-carry / half-address) constants
INT32_L1_SAFE_MAX_TERNARY_MACS: int = 16_384
INT32_MAX_SIGNED: int = 2_147_483_647

_POW3_6: Tuple[int, ...] = (1, 3, 9, 27, 81, 243)
_NF3_LUT8_CACHE: Dict[Tuple[str, Optional[int]], Tensor] = {}
_BASE3_DEC27_CACHE: Dict[Tuple[str, Optional[int]], Tensor] = {}
_BASE3_ENC27_CACHE: Dict[Tuple[str, Optional[int]], Tensor] = {}
_W_DNA_TABLE_CACHE: Dict[Tuple[Tuple[str, Optional[int]], int], Tensor] = {}


def nf3_lut8_tensor(device: torch.device | str = "cpu") -> Tensor:
    dk = _dev_key(device)
    t = _NF3_LUT8_CACHE.get(dk)
    if t is None:
        t = torch.tensor(NF3_LUT8_LIST, dtype=torch.float32, device=device)
        _NF3_LUT8_CACHE[dk] = t
    return t


def _base3_dec27_lut(device: torch.device | str = "cpu") -> Tensor:
    """Half-Address Split `27`-entry (`3-tap`) base-3 decode LUT `(27, 3)` `int8` (`729 = 27 x 27`)."""
    dk = _dev_key(device)
    t = _BASE3_DEC27_CACHE.get(dk)
    if t is None:
        rows = [[(c % 3) - 1, ((c // 3) % 3) - 1, ((c // 9) % 3) - 1] for c in range(27)]
        t = torch.tensor(rows, dtype=torch.int8, device=device)
        _BASE3_DEC27_CACHE[dk] = t
    return t


def _base3_enc27_lut(device: torch.device | str = "cpu") -> Tensor:
    """Half-Address Split `27`-entry (`3-tap`) base-3 encode LUT `(3, 3, 3)` `int32` (`27 + 27 = 54`)."""
    dk = _dev_key(device)
    t = _BASE3_ENC27_CACHE.get(dk)
    if t is None:
        cube = [[[d0 + 3 * d1 + 9 * d2 for d2 in range(3)] for d1 in range(3)] for d0 in range(3)]
        t = torch.tensor(cube, dtype=torch.int32, device=device)
        _BASE3_ENC27_CACHE[dk] = t
    return t


def half_address_xor_parity_recover(
    parity_total: Tensor,
    known_bits: Tensor,
    *,
    dim: int = -1,
) -> Tensor:
    """Recover a single dropped bit using 1-bit XOR parity: `p_0 = (p_tot ^ sum(p_1..p_k)) & 1`."""
    pt = parity_total.detach().to(torch.int32) & 1
    kb = known_bits.detach().to(torch.int32)
    return (pt ^ (kb.sum(dim=dim) & 1)) & 1


def check_16384_mac_int32_l1_guard(
    k_macs: int,
    *,
    act_abs_max: int = 128,
    bias_shift: int = 256,
) -> Dict[str, int | bool]:
    """Verify offset-balanced `INT32` L1 accumulator headroom (`256 + 16,384*128*256 < 2^31 - 1`)."""
    km = int(k_macs)
    am = int(act_abs_max)
    bs = int(bias_shift)
    if km < 0 or am < 0 or bs < 0:
        raise ValueError("k_macs, act_abs_max, and bias_shift must be non-negative integers.")
    worst_l1 = bs + km * am * 256
    return {
        "k_macs": km,
        "act_abs_max": am,
        "bias_shift": bs,
        "worst_case_l1": worst_l1,
        "int32_max": INT32_MAX_SIGNED,
        "safe_int32": worst_l1 <= INT32_MAX_SIGNED,
    }


def offset_balanced_unsigned_ternary_mac(w_ternary: Tensor, x_int: Tensor) -> Tensor:
    """Exact signed ternary GEMM/MAC using ONLY unsigned `{0, 1, 2}` weights & zero-carry chunks.

    Computes `W @ X == ((W + 1) @ X) - sum_k X[k]` along `K` in chunks of at most
    `INT32_L1_SAFE_MAX_TERNARY_MACS` (`16,384`) MACs so every chunk's `INT32` accumulator stays
    strictly below `2^31 - 1` (zero carry overflow).
    """
    if w_ternary.dim() != 2:
        raise ValueError(f"Expected 2D ternary weight matrix (M, K), got {tuple(w_ternary.shape)}.")
    is_vec = x_int.dim() == 1
    if x_int.dim() not in (1, 2):
        raise ValueError(f"Expected 1D (K,) or 2D (K, N) activation tensor, got {tuple(x_int.shape)}.")
    m, k = int(w_ternary.shape[0]), int(w_ternary.shape[1])
    if int(x_int.shape[0]) != k:
        raise ValueError(f"Inner dimension mismatch: W has K={k}, X has K={int(x_int.shape[0])}.")

    w_raw = w_ternary.detach()
    x_raw = x_int.detach().to(device=w_raw.device)
    if w_raw.is_floating_point():
        if not bool(torch.isfinite(w_raw).all().item()) or not bool((w_raw == w_raw.round()).all().item()):
            raise ValueError("Ternary weights must be finite integer values in {-1, 0, +1}.")
    if x_raw.is_floating_point():
        if not bool(torch.isfinite(x_raw).all().item()) or not bool((x_raw == x_raw.round()).all().item()):
            raise ValueError("Activations must be finite integer values.")
        if x_raw.numel() > 0:
            x_f64 = x_raw.to(torch.float64)
            if float(x_f64.abs().amax().item()) >= float(1 << 53):
                raise ValueError("Floating-point activations exceed exact integer range (|x| < 2^53).")
    w_i = w_raw.to(torch.int64)
    if w_i.numel() > 0 and bool(((w_i < -1) | (w_i > 1)).any().item()):
        raise ValueError("w_ternary entries must lie strictly in {-1, 0, +1}.")

    n = 1 if is_vec else int(x_raw.shape[1])
    if m == 0 or k == 0 or n == 0:
        out_empty = torch.zeros((m,) if is_vec else (m, n), dtype=torch.int64, device=w_raw.device)
        return out_empty

    x_i = x_raw.reshape(k, n).to(torch.int64)
    int64_min = -(1 << 63)
    if bool((x_i == int64_min).any().item()):
        raise ValueError("INT64_MIN activation is outside safe offset-balanced negation range.")
    act_max = int(x_i.abs().amax().item())
    # Keep each chunk strictly inside INT32 L1 bound: 256 + chunk * max(act_max, 1) * 256 <= INT32_MAX_SIGNED
    if act_max > 0:
        max_k_safe = max(1, (INT32_MAX_SIGNED - 256) // (max(act_max, 1) * 256))
        chunk_k = min(INT32_L1_SAFE_MAX_TERNARY_MACS, max_k_safe)
    else:
        chunk_k = INT32_L1_SAFE_MAX_TERNARY_MACS
    int64_max = (1 << 63) - 1
    if (2 * chunk_k * act_max) > int64_max or (k * act_max) > int64_max:
        raise OverflowError(
            f"Activation envelope |x|_max={act_max} with K={k} exceeds signed int64 exact accumulator range."
        )
    # Unsigned {0, 1, 2} offset-balanced weights (zero signed-weight carries!)
    w_u = (w_i + 1).to(torch.int64)
    acc = torch.zeros((m, n), dtype=torch.int64, device=w_raw.device)
    # Use float64 CUDA matmul ONLY when every partial sum is guaranteed exact (<= 2^53);
    # otherwise fall back to exact int64 CPU matmul so zero silent rounding ever occurs.
    f64_exact_safe = (2 * chunk_k * act_max) <= (1 << 53)
    use_f64_mm = w_raw.is_cuda and f64_exact_safe
    cpu_fallback = w_raw.is_cuda and not f64_exact_safe
    for off in range(0, k, chunk_k):
        end = min(k, off + chunk_k)
        x_ch = x_i[off:end]
        w_ch = w_u[:, off:end]
        if use_f64_mm:
            prod = torch.matmul(w_ch.to(torch.float64), x_ch.to(torch.float64)).to(torch.int64)
        elif cpu_fallback:
            prod = torch.matmul(w_ch.cpu(), x_ch.cpu()).to(w_raw.device)
        else:
            prod = torch.matmul(w_ch, x_ch)
        acc = acc + (prod - x_ch.sum(dim=0, keepdim=True))
    return acc.reshape(m) if is_vec else acc


def ternary_deadzone_snap(delta: Tensor, tau: Tensor | float) -> Tensor:
    """Odd-antisymmetric ternary dead-zone snap mapping R -> {-1, 0, +1} (`int8`).

    - `delta >=  tau` -> `+1`
    - `delta <= -tau` -> `-1`
    - `|delta| < tau` -> `0` (sparse silent consolidation)
    Satisfies `snap(-d) == -snap(d)` identically for all `tau > 0`.
    """
    d = delta.detach().float()
    if isinstance(tau, (int, float)):
        tf = float(tau)
        if not (tf > 0.0) or tf == float("inf"):
            raise ValueError("ternary_deadzone_snap threshold tau must be strictly positive and finite.")
        return ((d >= tf).to(torch.int8) - (d <= -tf).to(torch.int8))
    t = torch.as_tensor(tau, dtype=torch.float32, device=d.device)
    if not bool((t > 0.0).all().item()):
        raise ValueError("ternary_deadzone_snap threshold tau must be strictly positive and finite.")
    return ((d >= t).to(torch.int8) - (d <= -t).to(torch.int8))


def pack_base3_6tap_10bit(ternary_bx256x6: Tensor) -> Tensor:
    """Device-native Half-Address Split `27 + 27` pack of `(B, 256, 6)` `{-1,0,+1}` -> `(B, 320)` `uint8`.

    Uses exact base-3 encoding (`3^6 = 729 = 27 x 27 < 1,024 = 2^10`) packing 4 x 10-bit codes
    into 5 bytes across 64 groups (`64 * 5 = 320 B/Mote`, zero `.cpu()`, zero `int64`).
    """
    if ternary_bx256x6.dim() != 3 or int(ternary_bx256x6.shape[1]) != 256 or int(ternary_bx256x6.shape[2]) != 6:
        raise ValueError(f"Expected (B, 256, 6) ternary tensor, got {tuple(ternary_bx256x6.shape)}.")
    raw = ternary_bx256x6.detach()
    dev = raw.device
    b = int(raw.shape[0])
    if b == 0:
        return torch.empty((0, 320), dtype=torch.uint8, device=dev)
    if raw.is_floating_point():
        if not bool(torch.isfinite(raw).all().item()) or not bool((raw == raw.round()).all().item()):
            raise ValueError("Ternary taps must be finite integer values strictly in {-1, 0, +1}.")
    t = raw.to(torch.int32)
    if bool((raw.min() < -1).item()) or bool((raw.max() > 1).item()) if not raw.is_floating_point() else bool(((t < -1) | (t > 1)).any().item()):
        raise ValueError("Ternary taps must lie strictly in {-1, 0, +1}.")
    d = t + 1  # {0, 1, 2}
    enc27 = _base3_enc27_lut(dev)
    c_lo = enc27[d[:, :, 0], d[:, :, 1], d[:, :, 2]]
    c_hi = enc27[d[:, :, 3], d[:, :, 4], d[:, :, 5]]
    codes = (c_lo + 27 * c_hi).reshape(b, 64, 4)  # [0, 728]
    c0, c1, c2, c3 = codes[:, :, 0], codes[:, :, 1], codes[:, :, 2], codes[:, :, 3]
    b0 = (c0 & 0xFF).to(torch.uint8)
    b1 = (((c0 >> 8) & 0x03) | ((c1 & 0x3F) << 2)).to(torch.uint8)
    b2 = (((c1 >> 6) & 0x0F) | ((c2 & 0x0F) << 4)).to(torch.uint8)
    b3 = (((c2 >> 4) & 0x3F) | ((c3 & 0x03) << 6)).to(torch.uint8)
    b4 = ((c3 >> 2) & 0xFF).to(torch.uint8)
    return torch.stack((b0, b1, b2, b3, b4), dim=-1).reshape(b, 320)


def unpack_base3_6tap_10bit(packed_bx320_u8: Tensor) -> Tensor:
    """Device-native division-free Half-Address Split `27 + 27` unpack `(B, 320)` -> `(B, 256, 6)` `int8`."""
    raw = packed_bx320_u8.detach()
    if raw.dim() != 2 or int(raw.shape[1]) != 320:
        raise ValueError(f"Expected (B, 320) uint8 tensor, got {tuple(raw.shape)}.")
    dev = raw.device
    b = int(raw.shape[0])
    if b == 0:
        return torch.empty((0, 256, 6), dtype=torch.int8, device=dev)
    g = raw.reshape(b, 64, 5).to(torch.int32)
    b0, b1, b2, b3, b4 = g[:, :, 0], g[:, :, 1], g[:, :, 2], g[:, :, 3], g[:, :, 4]
    c0 = b0 | ((b1 & 0x03) << 8)
    c1 = ((b1 >> 2) & 0x3F) | ((b2 & 0x0F) << 6)
    c2 = ((b2 >> 4) & 0x0F) | ((b3 & 0x3F) << 4)
    c3 = ((b3 >> 6) & 0x03) | (b4 << 2)
    codes = torch.stack((c0, c1, c2, c3), dim=-1).reshape(b, 256)
    if bool((codes >= 729).any().item()):
        raise ValueError("Invalid base-3 10-bit code >= 729 encountered during unpack.")
    # Exact division-free / 27 for 0 <= c < 729: (c * 2428) >> 16 == c // 27
    c_hi = (codes * 2428) >> 16
    c_lo = codes - 27 * c_hi
    dec27 = _base3_dec27_lut(dev)
    return torch.cat((dec27[c_lo], dec27[c_hi]), dim=-1)


def pack_spinors_nf3_384b(psi_bx256x4: Tensor) -> Tuple[Tensor, Tensor]:
    """Device-native 7-midpoint pack of `(B, 256, 4)` spinors -> `(B, 384)` `uint8` + `(B, 8)` `FP16` scales.

    Zero `.cpu()` transfer and zero 5D `(B, 8, 32, 4, 8)` broadcast allocation; bit-exact to `v1.0.0`.
    """
    if psi_bx256x4.dim() != 3 or int(psi_bx256x4.shape[1]) != 256 or int(psi_bx256x4.shape[2]) != 4:
        raise ValueError(f"Expected (B, 256, 4) spinor tensor, got {tuple(psi_bx256x4.shape)}.")
    psi_f = psi_bx256x4.detach().float()
    dev = psi_f.device
    b = int(psi_f.shape[0])
    if b == 0:
        return (
            torch.empty((0, 384), dtype=torch.uint8, device=dev),
            torch.empty((0, 8), dtype=torch.float16, device=dev),
        )
    grp = torch.nan_to_num(psi_f.view(b, 8, 32, 4), nan=0.0, posinf=FP16_MAX_FINITE, neginf=-FP16_MAX_FINITE)
    scales_fp16 = grp.abs().amax(dim=(2, 3)).clamp(min=FP16_MIN_NORMAL, max=FP16_MAX_FINITE).to(torch.float16)
    safe_sc = scales_fp16.float().view(b, 8, 1, 1)
    x = torch.clamp(grp / safe_sc, -1.0, 1.0)
    t0, t1, t2, t3, t4, t5, t6 = NF3_MIDPOINTS_7
    idx = (
        (x > t0).to(torch.int32)
        + (x > t1).to(torch.int32)
        + (x > t2).to(torch.int32)
        + (x > t3).to(torch.int32)
        + (x > t4).to(torch.int32)
        + (x > t5).to(torch.int32)
        + (x > t6).to(torch.int32)
    ).reshape(b, 128, 8)
    # Pack 8 x 3-bit indices (24 bits) into 3 bytes (128 * 3 = 384 B).
    i0, i1, i2, i3 = idx[:, :, 0], idx[:, :, 1], idx[:, :, 2], idx[:, :, 3]
    i4, i5, i6, i7 = idx[:, :, 4], idx[:, :, 5], idx[:, :, 6], idx[:, :, 7]
    b0 = (i0 | (i1 << 3) | ((i2 & 0x03) << 6)).to(torch.uint8)
    b1 = (((i2 >> 2) & 0x01) | (i3 << 1) | (i4 << 4) | ((i5 & 0x01) << 7)).to(torch.uint8)
    b2 = (((i5 >> 1) & 0x03) | (i6 << 2) | (i7 << 5)).to(torch.uint8)
    return torch.stack((b0, b1, b2), dim=-1).reshape(b, 384), scales_fp16


def unpack_spinors_nf3_384b(packed_bx384_u8: Tensor, psi_scales_bx8_fp16: Tensor) -> Tensor:
    """Device-native unpack of `(B, 384)` `uint8` `4 x NF3` spinors + `(B, 8)` `FP16` scales -> `(B, 256, 4)`."""
    raw = packed_bx384_u8.detach()
    if raw.dim() != 2 or int(raw.shape[1]) != 384:
        raise ValueError(f"Expected (B, 384) uint8 tensor, got {tuple(raw.shape)}.")
    dev = raw.device
    b = int(raw.shape[0])
    if b == 0:
        return torch.empty((0, 256, 4), dtype=torch.float32, device=dev)
    lut = nf3_lut8_tensor(dev)
    g = raw.reshape(b, 128, 3).to(torch.int32)
    b0, b1, b2 = g[:, :, 0], g[:, :, 1], g[:, :, 2]
    i0 = b0 & 0x07
    i1 = (b0 >> 3) & 0x07
    i2 = ((b0 >> 6) & 0x03) | ((b1 & 0x01) << 2)
    i3 = (b1 >> 1) & 0x07
    i4 = (b1 >> 4) & 0x07
    i5 = ((b1 >> 7) & 0x01) | ((b2 & 0x03) << 1)
    i6 = (b2 >> 2) & 0x07
    i7 = (b2 >> 5) & 0x07
    idx = torch.stack((i0, i1, i2, i3, i4, i5, i6, i7), dim=-1).reshape(b, 8, 32, 4).long()
    sc = psi_scales_bx8_fp16.detach().to(device=dev, dtype=torch.float32).reshape(b, 8, 1, 1)
    return (lut[idx] * sc).reshape(b, 256, 4)


def _base_laminar_taps_cpu() -> Tensor:
    """Canonical (256, 6) laminar microcircuit NF4 base weights (exact match to column_engine default)."""
    lut = nf4_lut16_tensor("cpu")
    w = torch.zeros((256, 6), dtype=torch.float32)
    for tid in range(256):
        warp = tid >> 5
        lane = tid & 31
        nibs = [7, 7, 7, 7, 7, 7]
        if warp <= 5:
            nibs[0] = 9
            nibs[1] = 9
            if warp in (2, 3, 4, 5):
                nibs[4] = 13
            if warp in (0, 1):
                nibs[5] = 10
        elif warp == 6:
            nibs[0] = 9
            nibs[1] = 9
            nibs[4] = 11
        elif lane < 16:
            nibs[0] = 9
            nibs[1] = 9
            nibs[4] = 10
            nibs[5] = 9
        else:
            nibs[0] = 8
            nibs[1] = 8
            nibs[4] = 8
            nibs[5] = 10
        for k in range(6):
            w[tid, k] = lut[nibs[k]] * 0.25
    return w


_BASE_LAMINAR_TAPS_CPU: Tensor = _base_laminar_taps_cpu()


def _get_w_dna_table(genome_key: int, device: torch.device | str) -> Tensor:
    """Build/cache full `(64, 4, 256, 6)` `w_DNA` lookup table once per `(device, genome_key)`."""
    dev = torch.device(device)
    gk = int(genome_key) & 0xFFFFFFFF
    ck = (_dev_key(dev), gk)
    tbl = _W_DNA_TABLE_CACHE.get(ck)
    if tbl is not None:
        return tbl
    cpu_ck = (_dev_key("cpu"), gk)
    tbl_cpu = _W_DNA_TABLE_CACHE.get(cpu_ck)
    if tbl_cpu is None:
        # Single batched Philox pass across all 64 x 4 = 256 (area_id, archetype) seeds (bit-exact to v1.0.0!)
        ai_grid = torch.arange(64, dtype=torch.int64).unsqueeze(1).expand(64, 4)
        ar_grid = torch.arange(4, dtype=torch.int64).unsqueeze(0).expand(64, 4)
        seeds = ((ai_grid * 131 + ar_grid * 17) & 0xFFFFFFFF).reshape(256, 1)
        ctr = torch.arange(256 * 6, dtype=torch.int64).unsqueeze(0)
        lo = (ctr + seeds) & 0xFFFFFFFF
        hi = ((ctr >> 32) ^ (seeds >> 32) ^ gk) & 0xFFFFFFFF
        weyl = 0x9E3779B9
        rk = gk
        for _ in range(7):
            prod_lo = lo * 0x1F53
            prod_hi_mid = lo * 0xD251
            mid_shift = prod_lo + ((prod_hi_mid & 0xFFFF) << 16)
            p_lo = mid_shift & 0xFFFFFFFF
            carry = mid_shift >> 32
            p_hi = ((prod_hi_mid >> 16) + carry) & 0xFFFFFFFF
            lo = (p_hi ^ hi ^ rk) & 0xFFFFFFFF
            hi = p_lo
            rk = (rk + weyl) & 0xFFFFFFFF
        u = (((lo >> 8) & 0xFFFFFF).to(torch.float32) * (1.0 / 16_777_216.0)).reshape(64, 4, 256, 6)
        tbl_cpu = _BASE_LAMINAR_TAPS_CPU.view(1, 1, 256, 6) * (0.75 + 0.50 * u)
        # Strictly causal feedforward mask for archetype == 2 (cerebellar microzone)
        offsets = (-1, 1, -3, 3, -32, 32)
        tid = torch.arange(256, dtype=torch.int64)
        for k, off in enumerate(offsets):
            if k in (1, 3, 5):
                tbl_cpu[:, 2, :, k] = 0.0
            else:
                tbl_cpu[:, 2, (tid + off) < 0, k] = 0.0
        if len(_W_DNA_TABLE_CACHE) >= 32:
            _W_DNA_TABLE_CACHE.clear()
        _W_DNA_TABLE_CACHE[cpu_ck] = tbl_cpu
    if dev.type == "cpu":
        return tbl_cpu
    tbl = tbl_cpu.to(dev)
    _W_DNA_TABLE_CACHE[ck] = tbl
    return tbl


def genomic_w_dna_prior(
    area_id: Tensor | int,
    archetype: Tensor | int,
    *,
    device: torch.device | str = "cpu",
    genome_key: int = 0x51A7BEEF,
) -> Tensor:
    """Deterministic zero-byte (`0 B`) Philox genomic bottleneck prior `w_DNA` (O(1) device lookup).

    Returns `(256, 6)` float32 for scalar `int` inputs or `(B, 256, 6)` for 1-D batched
    `area_id` / `archetype` tensors. Identical across runs and hardware nodes; bit-exact to `v1.0.0`.
    """
    dev = torch.device(device)
    tbl = _get_w_dna_table(genome_key, dev)
    is_scalar = isinstance(area_id, int) and isinstance(archetype, int)
    if is_scalar:
        return tbl[int(area_id) & 63, int(archetype) & 3].clone()
    a_t = torch.as_tensor(area_id, dtype=torch.long, device=dev).detach().reshape(-1) & 63
    ar_t = torch.as_tensor(archetype, dtype=torch.long, device=dev).detach().reshape(-1) & 3
    if int(a_t.numel()) != int(ar_t.numel()):
        raise ValueError(f"area_id length {a_t.numel()} != archetype length {ar_t.numel()}.")
    if int(a_t.numel()) == 0:
        return torch.empty((0, 256, 6), dtype=torch.float32, device=dev)
    return tbl[a_t, ar_t]
