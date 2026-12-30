# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Marr-Albus 4-claw sparse procedural cerebellum (0 B mossy weights, 2 B/cell NF4).

Scales cleanly from Phase-1 seed (`50M` cells = `100 MB`) up to the full human cerebellum
(`69.03B` cells = `138.06 GB` live on upgraded PC #2 with `216 GiB` warm RAM).
Uses exact combinadic ranking/unranking over `C(64, 4) = 635,376` granule patterns with
strictly causal feedforward Purkinje/Golgi/stellate/basket computation (zero LayerNorm,
zero BatchNorm, zero buried MLPs, zero dense mossy matrix).
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, Sequence, Tuple

import torch
from torch import Tensor

from mote.nf4 import FP16_MIN_NORMAL, nf4_lut16_tensor, philox_2x32_uniform

MOSSY_FIBERS_CANONICAL: int = 64
CLAWS_PER_GRANULE: int = 4
GRANULE_4CLAW_PATTERNS: int = math.comb(MOSSY_FIBERS_CANONICAL, CLAWS_PER_GRANULE)  # 635,376
BYTES_PER_CEREBELLAR_CELL: int = 2  # 4 x 4-bit NF4 (Purkinje, Golgi, stellate, basket)
PHASE1_CEREBELLAR_SEED_CELLS: int = 50_000_000
WHOLE_BRAIN_CEREBELLAR_CELLS: int = 69_030_000_000
MICROZONE_SCALE_GROUP: int = 4_096


def _comb_table_4(n_max: int = MOSSY_FIBERS_CANONICAL) -> Tuple[Tuple[int, ...], ...]:
    """Precompute small scalar binomial table C(n, k) for k in 0..4 (tiny constant)."""
    return tuple(tuple(math.comb(n, k) for k in range(5)) for n in range(n_max + 1))


_COMB4 = _comb_table_4(MOSSY_FIBERS_CANONICAL)


def rank_4claw_tuple(claws: Tensor | Sequence[int]) -> Tensor | int:
    """Rank strictly ascending 4-claw mossy fiber tuples `0 <= c0 < c1 < c2 < c3 < 64`.

    Computes exact lexicographic combinadic index `C(c0,1) + C(c1,2) + C(c2,3) + C(c3,4)`
    mapping bijectively onto `[0, 635_376)`.
    """
    if isinstance(claws, Tensor):
        t = claws.detach().to(dtype=torch.int64)
        single = t.dim() == 1
        if single:
            if int(t.numel()) != 4:
                raise ValueError(f"Expected 4 claws, got shape {tuple(t.shape)}.")
            t = t.unsqueeze(0)
        elif t.dim() != 2 or int(t.shape[1]) != 4:
            raise ValueError(f"Expected shape (4,) or (N, 4), got {tuple(t.shape)}.")
        c0, c1, c2, c3 = t[:, 0], t[:, 1], t[:, 2], t[:, 3]
        if bool((c0 < 0).any().item()) or bool((c3 >= MOSSY_FIBERS_CANONICAL).any().item()):
            raise ValueError(f"Claw indices must lie in [0, {MOSSY_FIBERS_CANONICAL - 1}].")
        if bool(((c0 >= c1) | (c1 >= c2) | (c2 >= c3)).any().item()):
            raise ValueError("Claw tuples must be strictly ascending (c0 < c1 < c2 < c3).")
        idx = (
            c0
            + (c1 * (c1 - 1)) // 2
            + (c2 * (c2 - 1) * (c2 - 2)) // 6
            + (c3 * (c3 - 1) * (c3 - 2) * (c3 - 3)) // 24
        )
        return int(idx[0].item()) if single else idx

    seq = [int(x) for x in claws]
    if len(seq) != 4:
        raise ValueError(f"Expected 4 claws, got {len(seq)}.")
    c0, c1, c2, c3 = seq
    if not (0 <= c0 < c1 < c2 < c3 < MOSSY_FIBERS_CANONICAL):
        raise ValueError(
            f"Claw tuple {(c0, c1, c2, c3)} must satisfy 0 <= c0 < c1 < c2 < c3 < {MOSSY_FIBERS_CANONICAL}."
        )
    return (
        c0
        + (c1 * (c1 - 1)) // 2
        + (c2 * (c2 - 1) * (c2 - 2)) // 6
        + (c3 * (c3 - 1) * (c3 - 2) * (c3 - 3)) // 24
    )


def unrank_4claw_index(idx: Tensor | int) -> Tensor:
    """Invert combinadic index in `[0, 635_376)` to exact ascending 4-claw mossy indices.

    Zero mossy weight matrix stored (`0 B` procedural expansion).
    """
    if isinstance(idx, int):
        v = int(idx)
        if not (0 <= v < GRANULE_4CLAW_PATTERNS):
            raise IndexError(f"4-claw index {v} out of range [0, {GRANULE_4CLAW_PATTERNS}).")
        out = [0, 0, 0, 0]
        rem = v
        for k in (4, 3, 2, 1):
            # Largest c in [k-1, 63] with C(c, k) <= rem
            lo, hi = k - 1, MOSSY_FIBERS_CANONICAL - 1
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if _COMB4[mid][k] <= rem:
                    lo = mid
                else:
                    hi = mid - 1
            out[k - 1] = lo
            rem -= _COMB4[lo][k]
        return torch.tensor(out, dtype=torch.int64)

    t = idx.detach().to(dtype=torch.int64)
    if t.numel() == 0:
        return torch.empty((*t.shape, 4), dtype=torch.int64, device=t.device)
    if bool((t < 0).any().item()) or bool((t >= GRANULE_4CLAW_PATTERNS).any().item()):
        raise IndexError(f"4-claw indices must lie in [0, {GRANULE_4CLAW_PATTERNS}).")
    flat = t.reshape(-1)
    rem = flat.clone()
    out_t = torch.empty((int(flat.numel()), 4), dtype=torch.int64, device=t.device)
    for k in (4, 3, 2, 1):
        table_k = torch.tensor([_COMB4[n][k] for n in range(MOSSY_FIBERS_CANONICAL)], dtype=torch.int64, device=t.device)
        # searchsorted(right=True) - 1 returns largest c with C(c, k) <= rem
        c = torch.searchsorted(table_k, rem, right=True) - 1
        c = c.clamp(min=k - 1, max=MOSSY_FIBERS_CANONICAL - 1)
        out_t[:, k - 1] = c
        rem = rem - table_k[c]
    return out_t.reshape(*t.shape, 4)


def _quantize_nf4_nibble_sr(
    val_norm: Tensor,
    lut: Tensor,
    *,
    step_seed: int = 0,
) -> Tensor:
    """Quantize normalized tensor in `[-1, 1]` to 4-bit NF4 indices using unbiased Philox SR."""
    x = val_norm.float().clamp(-1.0, 1.0)
    idx_hi = torch.searchsorted(lut, x).clamp(min=1, max=15)
    idx_lo = idx_hi - 1
    lo_val = lut[idx_lo]
    hi_val = lut[idx_hi]
    prob_hi = ((x - lo_val) / (hi_val - lo_val).clamp_min(1e-8)).clamp(0.0, 1.0)
    u = philox_2x32_uniform(x.shape, device=x.device, step_seed=step_seed)
    return torch.where(u < prob_hi, idx_hi, idx_lo).to(torch.uint8)


class MarrAlbus4ClawCerebellum:
    """Procedural 4-claw mossy-to-granule sparse cerebellum with `2 B/cell` NF4 storage.

    Each stored cerebellar cell packs 4 x 4-bit NF4 nibbles into 2 bytes:
      - byte 0 low  nibble (0..3): Purkinje parallel-fiber synaptic weight
      - byte 0 high nibble (4..7): Golgi feedback threshold modulation
      - byte 1 low  nibble (0..3): stellate dendritic inhibition weight
      - byte 1 high nibble (4..7): basket somatic shunt weight
    Mossy-to-granule connectivity is 100% procedural (`0 B` mossy weights, zero dense matrix).
    """

    mossy_weight_bytes: int = 0
    bytes_per_cell: int = BYTES_PER_CEREBELLAR_CELL

    def __init__(
        self,
        n_cells: int = 65_536,
        *,
        n_outputs: int = 16,
        device: torch.device | str = "cpu",
        seed: int = 20261230,
    ) -> None:
        if n_cells <= 0:
            raise ValueError("n_cells must be positive.")
        if n_outputs <= 0:
            raise ValueError("n_outputs must be positive.")
        self.n_cells = int(n_cells)
        self.n_outputs = int(n_outputs)
        self.device = torch.device(device)
        self._sr_step = 0

        # Exact 2 B/cell compact storage (`4 x 4-bit NF4` per cell).
        # Initialize Purkinje=7 (0.0), Golgi=9 (+0.16), stellate=8 (+0.08), basket=8 (+0.08).
        self.cell_nf4_u8 = torch.empty((self.n_cells, 2), dtype=torch.uint8, device=self.device)
        self.cell_nf4_u8[:, 0] = 7 | (9 << 4)
        self.cell_nf4_u8[:, 1] = 8 | (8 << 4)

        n_zones = max(1, (self.n_cells + MICROZONE_SCALE_GROUP - 1) // MICROZONE_SCALE_GROUP)
        self.zone_scales_fp16 = torch.full((n_zones, 4), 0.25, dtype=torch.float16, device=self.device)
        # Seed mild deterministic variation on Purkinje nibble (index 6..8 around 0.0)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        init_jit = torch.randint(6, 9, (self.n_cells,), generator=gen, dtype=torch.uint8).to(self.device)
        self.cell_nf4_u8[:, 0] = init_jit | (9 << 4)

    @property
    def storage_bytes(self) -> int:
        return int(self.cell_nf4_u8.numel() * self.cell_nf4_u8.element_size())

    @property
    def total_storage_bytes(self) -> int:
        return self.storage_bytes + int(self.zone_scales_fp16.numel() * self.zone_scales_fp16.element_size())

    def _unpack_cells(self, cell_ids: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        raw = self.cell_nf4_u8[cell_ids]  # (M, 2) uint8
        lut = nf4_lut16_tensor(self.device)
        zones = (cell_ids // MICROZONE_SCALE_GROUP).clamp(0, int(self.zone_scales_fp16.shape[0]) - 1)
        sc = self.zone_scales_fp16[zones].float()  # (M, 4)
        w_purk = lut[(raw[:, 0] & 0x0F).long()] * sc[:, 0]
        w_golgi = lut[((raw[:, 0] >> 4) & 0x0F).long()] * sc[:, 1]
        w_stell = lut[(raw[:, 1] & 0x0F).long()] * sc[:, 2]
        w_bask = lut[((raw[:, 1] >> 4) & 0x0F).long()] * sc[:, 3]
        return w_purk, w_golgi, w_stell, w_bask

    def _active_granule_ids(self, mossy_64: Tensor, top_m: int) -> Tuple[Tensor, Tensor]:
        m = max(4, min(12, int(top_m)))
        top_vals, top_idx = torch.topk(mossy_64.abs(), k=m)
        sorted_pos = torch.argsort(top_idx)
        s_idx = top_idx[sorted_pos]
        s_raw = mossy_64[s_idx]
        idx_cpu = s_idx.detach().cpu().tolist()
        pos_list = list(itertools.combinations(range(m), 4))
        tuples = torch.tensor(
            [[idx_cpu[a], idx_cpu[b], idx_cpu[c], idx_cpu[d]] for a, b, c, d in pos_list],
            dtype=torch.int64,
            device=self.device,
        )
        pos_t = torch.tensor(pos_list, dtype=torch.long, device=self.device)
        g_ids = rank_4claw_tuple(tuples)
        assert isinstance(g_ids, Tensor)
        # RMS-free conjunctive activity preserves bipolar [+2,+2,-2,-2] magnitude while keeping dominant sign.
        raw_4 = s_raw[pos_t]
        raw_sum = raw_4.sum(dim=-1)
        g_sign = torch.where(raw_sum >= 0.0, torch.ones_like(raw_sum), -torch.ones_like(raw_sum))
        g_act = g_sign * raw_4.abs().mean(dim=-1)
        return g_ids, g_act

    def forward_sparse(
        self,
        mossy_64: Tensor,
        *,
        top_m: int = 8,
        golgi_gain: float = 0.25,
        cell_offset: int = 0,
    ) -> Dict[str, Tensor]:
        """Strictly causal feedforward Marr-Albus 4-claw sparse pass (zero recurrence)."""
        mf = mossy_64.detach().to(device=self.device, dtype=torch.float32).reshape(MOSSY_FIBERS_CANONICAL)
        g_ids, g_raw = self._active_granule_ids(mf, top_m=top_m)
        cell_ids = (int(cell_offset) + g_ids) % self.n_cells
        w_purk, w_golgi, w_stell, w_bask = self._unpack_cells(cell_ids)

        # Golgi subtractive threshold + molecular-layer stellate/basket rational shunt
        thr = golgi_gain * w_golgi.abs()
        g_fire = torch.sign(g_raw) * (g_raw.abs() - thr).clamp_min(0.0)
        contrib = (w_purk * g_fire) / (1.0 + w_stell.abs() + w_bask.abs())

        out = torch.zeros((self.n_outputs,), dtype=torch.float32, device=self.device)
        out_idx = g_ids % self.n_outputs
        out.index_add_(0, out_idx, contrib)
        # Per-output rational gain cap (zero LayerNorm/sqrt)
        out = out / (1.0 + 0.1 * out.abs())
        return {
            "dentate_out": out,
            "active_granule_ids": g_ids,
            "granule_activity": g_fire,
            "contrib": contrib,
        }

    def adapt_climbing_error(
        self,
        active_granule_ids: Tensor,
        granule_activity: Tensor,
        climbing_error: Tensor,
        *,
        lr: float = 0.05,
        cell_offset: int = 0,
        step_seed: int | None = None,
    ) -> float:
        """Apply Marr-Albus LTD/LTP teaching update to Purkinje 4-bit NF4 nibbles via Philox SR.

        Safely aggregates colliding cell updates via `index_add_`, clamps FP16 zone scales
        to `<= 65504.0` (never +Inf/NaN), and requantizes untouched neighbor cells in any
        microzone whose shared FP16 scale increases.
        """
        self._sr_step += 1
        seed = self._sr_step if step_seed is None else int(step_seed)
        g_ids = active_granule_ids.detach().to(device=self.device, dtype=torch.long).reshape(-1)
        if g_ids.numel() == 0:
            return 0.0
        g_act = granule_activity.detach().to(device=self.device, dtype=torch.float32).reshape(-1)
        err = climbing_error.detach().to(device=self.device, dtype=torch.float32).reshape(self.n_outputs)
        cell_ids = (int(cell_offset) + g_ids) % self.n_cells
        out_idx = g_ids % self.n_outputs

        lut = nf4_lut16_tensor(self.device)
        # Aggregate colliding deltas deterministically per unique cell_id before quantizing.
        raw_delta = float(lr) * err[out_idx] * g_act
        uniq_c, inv = torch.unique(cell_ids, return_inverse=True)
        delta_agg = torch.zeros((int(uniq_c.numel()),), dtype=torch.float32, device=self.device)
        delta_agg.index_add_(0, inv, raw_delta)

        zones = (uniq_c // MICROZONE_SCALE_GROUP).clamp(0, int(self.zone_scales_fp16.shape[0]) - 1)
        sc_p = self.zone_scales_fp16[zones, 0].float().clamp_min(FP16_MIN_NORMAL)
        raw_b0 = self.cell_nf4_u8[uniq_c, 0]
        w_cur = lut[(raw_b0 & 0x0F).long()] * sc_p
        w_new = torch.clamp(w_cur + delta_agg, min=-65_504.0, max=65_504.0)

        # If a microzone's shared FP16 scale must grow, requantize ALL cells in that zone first
        # so untouched neighbor weights do NOT get multiplied by (new_sc / old_sc)!
        needed = w_new.abs().clamp(min=FP16_MIN_NORMAL, max=65_504.0)
        if bool((needed > sc_p).any().item()):
            for z_int in torch.unique(zones).tolist():
                z = int(z_int)
                m_z = zones == z
                z_need = float(needed[m_z].max().item())
                old_sc = float(self.zone_scales_fp16[z, 0].float().item())
                if z_need > old_sc:
                    new_sc = min(65_504.0, z_need)
                    lo_i = z * MICROZONE_SCALE_GROUP
                    hi_i = min(self.n_cells, lo_i + MICROZONE_SCALE_GROUP)
                    b0_zone = self.cell_nf4_u8[lo_i:hi_i, 0]
                    w_zone = lut[(b0_zone & 0x0F).long()] * old_sc
                    nib_zone = _quantize_nf4_nibble_sr(w_zone / new_sc, lut, step_seed=seed + z + 1) & 0x0F
                    self.cell_nf4_u8[lo_i:hi_i, 0] = (b0_zone & 0xF0) | nib_zone
                    self.zone_scales_fp16[z, 0] = torch.tensor(new_sc, dtype=torch.float16, device=self.device)
            sc_p = self.zone_scales_fp16[zones, 0].float().clamp_min(FP16_MIN_NORMAL)

        raw_b0_fresh = self.cell_nf4_u8[uniq_c, 0]
        new_nib = _quantize_nf4_nibble_sr(w_new / sc_p, lut, step_seed=seed) & 0x0F
        self.cell_nf4_u8[uniq_c, 0] = (raw_b0_fresh & 0xF0) | new_nib
        return float(raw_delta.abs().mean().item())

    @staticmethod
    def scaling_audit(
        n_cells: int = WHOLE_BRAIN_CEREBELLAR_CELLS,
        *,
        warm_ram_gib_budget: float = 216.0,
        cortical_warm_bytes: int = 11_667_000_000 * 6,
    ) -> Dict[str, object]:
        """Verify memory fit from Phase-1 seed (`50M`) up to `69.03B` human cerebellum (`2 B/cell`)."""
        n = int(n_cells)
        cell_bytes = n * BYTES_PER_CEREBELLAR_CELL
        zone_count = (n + MICROZONE_SCALE_GROUP - 1) // MICROZONE_SCALE_GROUP
        zone_scale_bytes = zone_count * 4 * 2  # 4 x FP16 per microzone
        budget_bytes = int(warm_ram_gib_budget * (1024 ** 3))
        total_warm = cortical_warm_bytes + cell_bytes + zone_scale_bytes
        return {
            "n_cells": n,
            "mossy_fibers": MOSSY_FIBERS_CANONICAL,
            "claws_per_granule": CLAWS_PER_GRANULE,
            "granule_4claw_patterns": GRANULE_4CLAW_PATTERNS,
            "mossy_weight_bytes": 0,
            "bytes_per_cell": BYTES_PER_CEREBELLAR_CELL,
            "cell_storage_bytes": cell_bytes,
            "cell_storage_gb": cell_bytes / 1e9,
            "zone_scale_bytes": zone_scale_bytes,
            "total_warm_bytes_with_cortex": total_warm,
            "warm_budget_bytes": budget_bytes,
            "fits_upgraded_pc2": total_warm <= budget_bytes,
        }
