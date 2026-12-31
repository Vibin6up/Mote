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
from typing import Dict, List, Sequence, Tuple

import torch
from torch import Tensor

from mote.nf4 import FP16_MIN_NORMAL, nf4_lut16_tensor, philox_2x32_uniform, ternary_deadzone_snap

MOSSY_FIBERS_CANONICAL: int = 64
CLAWS_PER_GRANULE: int = 4
GRANULE_4CLAW_PATTERNS: int = math.comb(MOSSY_FIBERS_CANONICAL, CLAWS_PER_GRANULE)  # 635,376
BYTES_PER_CEREBELLAR_CELL: int = 2  # 4 x 4-bit NF4 (Purkinje, Golgi, stellate, basket)
CEREBELLUM_MODE_NF4_2B: str = "nf4_2byte"
CEREBELLUM_MODE_SPARSE_TERNARY_6BIT: str = "sparse_ternary_6bit"
VALID_CEREBELLUM_MODES: Tuple[str, ...] = (CEREBELLUM_MODE_NF4_2B, CEREBELLUM_MODE_SPARSE_TERNARY_6BIT)
PHASE1_CEREBELLAR_SEED_CELLS: int = 50_000_000
WHOLE_BRAIN_CEREBELLAR_CELLS: int = 69_030_000_000
MICROZONE_SCALE_GROUP: int = 4_096

# Exact 33-element bijection over all 2-sparse 4-zone ternary vectors {-1, 0, +1}^4 (nnz <= 2):
#   1 (nnz=0) + 4*2 (nnz=1) + 6*4 (nnz=2) = 33 <= 64 (6 bits/cell = 0.75 B/cell -> 48.22 GiB @ 69.03B).
TWO_SPARSE_4ZONE_TERNARY_LUT33: Tuple[Tuple[int, int, int, int], ...] = tuple(
    v
    for v in itertools.product((-1, 0, 1), repeat=4)
    if sum(1 for x in v if x != 0) <= 2
)
if len(TWO_SPARSE_4ZONE_TERNARY_LUT33) != 33:
    raise AssertionError(f"Expected 33 2-sparse ternary vectors, got {len(TWO_SPARSE_4ZONE_TERNARY_LUT33)}.")
_TWO_SPARSE_LUT_TO_CODE: Dict[Tuple[int, int, int, int], int] = {
    v: i for i, v in enumerate(TWO_SPARSE_4ZONE_TERNARY_LUT33)
}


_COMB4_POS_CACHE: Dict[Tuple[int, str, Optional[int]], Tensor] = {}
_LUT81_CACHE: Dict[Tuple[str, Optional[int]], Tensor] = {}
_LUT33_I8_CACHE: Dict[Tuple[str, Optional[int]], Tensor] = {}


def _dev_key_cb(device: torch.device | str) -> Tuple[str, Optional[int]]:
    d = torch.device(device)
    return (d.type, d.index)


def _lut81_device(device: torch.device) -> Tensor:
    k = _dev_key_cb(device)
    t = _LUT81_CACHE.get(k)
    if t is None:
        t = _ENCODED_81_TO_33.to(device=device)
        _LUT81_CACHE[k] = t
    return t


def _lut33_i8_device(device: torch.device) -> Tensor:
    k = _dev_key_cb(device)
    t = _LUT33_I8_CACHE.get(k)
    if t is None:
        t = torch.tensor(TWO_SPARSE_4ZONE_TERNARY_LUT33, dtype=torch.int8, device=device)
        _LUT33_I8_CACHE[k] = t
    return t


def _comb4_pos_table(m: int, device: torch.device) -> Tensor:
    k = (int(m), device.type, device.index)
    t = _COMB4_POS_CACHE.get(k)
    if t is None:
        t = torch.tensor(list(itertools.combinations(range(int(m)), 4)), dtype=torch.long, device=device)
        _COMB4_POS_CACHE[k] = t
    return t


def encode_2sparse_4zone_6bit(vec_nx4: Tensor) -> Tensor:
    """Device-native bijection: 2-sparse 4-zone ternary `{-1, 0, +1}^4` -> `6-bit` codes `[0, 32]`.

    Any row with `nnz > 2` projects cleanly onto its top-2 magnitude zones before encoding.
    """
    t = vec_nx4.detach().to(dtype=torch.float32)
    dev = t.device
    single = t.dim() == 1
    if single:
        if int(t.numel()) != 4:
            raise ValueError(f"Expected 4 zones, got shape {tuple(t.shape)}.")
        t = t.unsqueeze(0)
    elif t.dim() != 2 or int(t.shape[1]) != 4:
        raise ValueError(f"Expected shape (N, 4) or (4,), got {tuple(t.shape)}.")
    n = int(t.shape[0])
    if n == 0:
        return torch.empty((0,), dtype=torch.uint8, device=dev)
    if not bool(torch.isfinite(t).all().item()):
        raise ValueError("Non-finite NaN/Inf values in encode_2sparse_4zone_6bit input.")
    s = torch.sign(t).to(torch.int64)
    nnz = (s != 0).sum(dim=-1)
    if bool((nnz > 2).any().item()):
        top2 = torch.topk(t.abs(), k=2, dim=-1).indices
        mask = torch.zeros_like(s, dtype=torch.bool)
        mask.scatter_(1, top2, True)
        s = torch.where(mask, s, torch.zeros_like(s))
    pows = torch.tensor((27, 9, 3, 1), dtype=torch.int64, device=dev)
    b3_idx = ((s + 1) * pows.unsqueeze(0)).sum(dim=-1)
    codes = _lut81_device(dev)[b3_idx].to(torch.uint8)
    return codes[0] if single else codes


def _build_lut81_to_33() -> Tensor:
    lut = torch.zeros((81,), dtype=torch.int64)
    for v, code in _TWO_SPARSE_LUT_TO_CODE.items():
        idx = (v[0] + 1) * 27 + (v[1] + 1) * 9 + (v[2] + 1) * 3 + (v[3] + 1)
        lut[idx] = code
    return lut


_ENCODED_81_TO_33: Tensor = _build_lut81_to_33()


def decode_2sparse_4zone_6bit(codes_u8: Tensor) -> Tensor:
    """Device-native decode of `6-bit` codes `[0, 32]` -> exact `(N, 4)` `int8` ternary vectors."""
    c = codes_u8.detach().to(dtype=torch.int64)
    dev = c.device
    single = c.dim() == 0
    if single:
        c = c.unsqueeze(0)
    if c.numel() > 0 and (bool((c < 0).any().item()) or bool((c >= 33).any().item())):
        raise ValueError("6-bit 2-sparse cerebellar codes must lie strictly in [0, 32].")
    tbl = _lut33_i8_device(dev)
    out = tbl[c.reshape(-1)].reshape(*c.shape, 4)
    return out[0] if single else out


def pack_6bit_codes_to_bytes(codes_u8: Tensor) -> Tensor:
    """Device-native pack of `N` `6-bit` codes into exact `ceil(3N / 4)` bytes (`0.75 B/cell`)."""
    c = codes_u8.detach().to(dtype=torch.uint8).reshape(-1)
    dev = c.device
    n = int(c.numel())
    if n == 0:
        return torch.empty((0,), dtype=torch.uint8, device=dev)
    if bool((c >= 64).any().item()):
        raise ValueError("6-bit codes must lie in [0, 63].")
    pad = (-n) % 4
    if pad:
        c = torch.cat([c, torch.zeros((pad,), dtype=torch.uint8, device=dev)], dim=0)
    g = c.to(torch.int32).view(-1, 4)
    c0, c1, c2, c3 = g[:, 0], g[:, 1], g[:, 2], g[:, 3]
    out = torch.empty((int(g.shape[0]) * 3,), dtype=torch.uint8, device=dev)
    out[0::3] = (c0 | ((c1 & 0x03) << 6)).to(torch.uint8)
    out[1::3] = (((c1 >> 2) & 0x0F) | ((c2 & 0x0F) << 4)).to(torch.uint8)
    out[2::3] = (((c2 >> 4) & 0x03) | (c3 << 2)).to(torch.uint8)
    return out[: (n * 3 + 3) // 4]


def unpack_6bit_codes_from_bytes(packed_u8: Tensor, n_cells: int) -> Tensor:
    """Device-native unpack of exact `ceil(3N / 4)` bytes back into `N` `6-bit` `uint8` codes."""
    n = int(n_cells)
    dev = packed_u8.device
    if n == 0:
        return torch.empty((0,), dtype=torch.uint8, device=dev)
    expected = (n * 3 + 3) // 4
    raw = packed_u8.detach().to(dtype=torch.uint8).reshape(-1)
    if int(raw.numel()) < expected:
        raise ValueError(f"Expected >= {expected} packed bytes for {n} cells, got {raw.numel()}.")
    raw = raw[:expected]
    pad_b = (-expected) % 3
    if pad_b:
        raw = torch.cat([raw, torch.zeros((pad_b,), dtype=torch.uint8, device=dev)], dim=0)
    g = raw.to(torch.int32).view(-1, 3)
    b0, b1, b2 = g[:, 0], g[:, 1], g[:, 2]
    c0 = b0 & 0x3F
    c1 = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
    c2 = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
    c3 = (b2 >> 2) & 0x3F
    return torch.stack((c0, c1, c2, c3), dim=-1).reshape(-1)[:n].to(torch.uint8)


def _comb_table_4(n_max: int = MOSSY_FIBERS_CANONICAL) -> Tuple[Tuple[int, ...], ...]:
    """Precompute small scalar binomial table C(n, k) for k in 0..4 (tiny constant)."""
    return tuple(tuple(math.comb(n, k) for k in range(5)) for n in range(n_max + 1))


_COMB4 = _comb_table_4(MOSSY_FIBERS_CANONICAL)


def rank_4claw_tuple(claws: Tensor | Sequence[int], *, validate: bool = True) -> Tensor | int:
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
        if validate:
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
    """Quantize normalized tensor in `[-1, 1]` to 4-bit NF4 indices using unbiased Philox SR (NaN-safe)."""
    x = torch.nan_to_num(val_norm.float(), nan=0.0, posinf=1.0, neginf=-1.0).clamp(-1.0, 1.0)
    idx_hi = torch.searchsorted(lut, x).clamp(min=1, max=15)
    idx_lo = idx_hi - 1
    lo_val = lut[idx_lo]
    hi_val = lut[idx_hi]
    prob_hi = ((x - lo_val) / (hi_val - lo_val).clamp_min(1e-8)).clamp(0.0, 1.0)
    u = philox_2x32_uniform(x.shape, device=x.device, step_seed=step_seed)
    res = torch.where(u < prob_hi, idx_hi, idx_lo).to(torch.uint8)
    return torch.where(torch.isfinite(val_norm), res, torch.zeros_like(res))


class MarrAlbus4ClawCerebellum:
    """Procedural 4-claw mossy-to-granule sparse cerebellum (`2 B/cell` NF4 or `0.75 B/cell` 6-bit).

    Modes:
      - `nf4_2byte` (default): `4 x 4-bit NF4` nibbles per cell (`2 B/cell`, `138.06 GB` @ `69.03B`).
      - `sparse_ternary_6bit`: exact `33 <= 64` bijection over 2-sparse 4-zone ternary vectors
        packed `4` cells per `3` bytes (`0.75 B/cell`, **`48.22 GiB`** @ `69.03B`).
    Mossy-to-granule connectivity is 100% procedural (`0 B` mossy weights, zero dense matrix).
    """

    mossy_weight_bytes: int = 0

    def __init__(
        self,
        n_cells: int = 65_536,
        *,
        n_outputs: int = 16,
        device: torch.device | str = "cpu",
        seed: int = 20261230,
        cerebellum_mode: str = CEREBELLUM_MODE_NF4_2B,
    ) -> None:
        if n_cells <= 0:
            raise ValueError("n_cells must be positive.")
        if n_outputs <= 0:
            raise ValueError("n_outputs must be positive.")
        if cerebellum_mode not in VALID_CEREBELLUM_MODES:
            raise ValueError(
                f"Unknown cerebellum_mode {cerebellum_mode!r}; expected one of {VALID_CEREBELLUM_MODES}."
            )
        self.n_cells = int(n_cells)
        self.n_outputs = int(n_outputs)
        self.device = torch.device(device)
        self.cerebellum_mode = str(cerebellum_mode)
        self.is_6bit = self.cerebellum_mode == CEREBELLUM_MODE_SPARSE_TERNARY_6BIT
        self.bytes_per_cell: float = 0.75 if self.is_6bit else float(BYTES_PER_CEREBELLAR_CELL)
        self._sr_step = 0

        n_zones = max(1, (self.n_cells + MICROZONE_SCALE_GROUP - 1) // MICROZONE_SCALE_GROUP)
        self.zone_scales_fp16 = torch.full((n_zones, 4), 0.25, dtype=torch.float16, device=self.device)
        gen = torch.Generator(device="cpu").manual_seed(seed)

        if self.is_6bit:
            # Exact 0.75 B/cell packed 6-bit 2-sparse storage (4 cells per 3 bytes), chunked <= 65,536 cells!
            self.cell_nf4_u8 = torch.empty((0, 2), dtype=torch.uint8, device=self.device)
            total_bytes = (self.n_cells * 3 + 3) // 4
            self.cell_6bit_packed_u8 = torch.empty((total_bytes,), dtype=torch.uint8, device=self.device)
            chunk_cells = 65_536  # multiple of 4 cells -> exact 49,152 packed bytes per chunk
            for start in range(0, self.n_cells, chunk_cells):
                cnt = min(chunk_cells, self.n_cells - start)
                z0 = torch.randint(-1, 2, (cnt,), generator=gen, dtype=torch.int64)
                z1 = torch.ones((cnt,), dtype=torch.int64)
                z_zero = torch.zeros((cnt,), dtype=torch.int64)
                init_vec = torch.stack((z0, z1, z_zero, z_zero), dim=-1)
                codes = encode_2sparse_4zone_6bit(init_vec)
                packed_chunk = pack_6bit_codes_to_bytes(codes)
                b_off = (start * 3) // 4
                self.cell_6bit_packed_u8[b_off : b_off + int(packed_chunk.numel())].copy_(packed_chunk.to(self.device))
            self._lut33_f32 = torch.tensor(TWO_SPARSE_4ZONE_TERNARY_LUT33, dtype=torch.float32, device=self.device)
        else:
            # Exact 2 B/cell compact storage (`4 x 4-bit NF4` per cell), chunked <= 65,536 cells!
            self.cell_6bit_packed_u8 = torch.empty((0,), dtype=torch.uint8, device=self.device)
            self._lut33_f32 = torch.empty((0, 4), dtype=torch.float32, device=self.device)
            self.cell_nf4_u8 = torch.empty((self.n_cells, 2), dtype=torch.uint8, device=self.device)
            self.cell_nf4_u8[:, 1] = 8 | (8 << 4)
            chunk_cells = 65_536
            for start in range(0, self.n_cells, chunk_cells):
                cnt = min(chunk_cells, self.n_cells - start)
                init_jit = torch.randint(6, 9, (cnt,), generator=gen, dtype=torch.uint8)
                self.cell_nf4_u8[start : start + cnt, 0].copy_((init_jit | (9 << 4)).to(self.device))

    @property
    def storage_bytes(self) -> int:
        if self.is_6bit:
            return int(self.cell_6bit_packed_u8.numel() * self.cell_6bit_packed_u8.element_size())
        return int(self.cell_nf4_u8.numel() * self.cell_nf4_u8.element_size())

    @property
    def total_storage_bytes(self) -> int:
        return self.storage_bytes + int(self.zone_scales_fp16.numel() * self.zone_scales_fp16.element_size())

    def _read_6bit_codes(self, cell_ids: Tensor) -> Tensor:
        """O(|cell_ids|) indexed read of 6-bit codes from `cell_6bit_packed_u8`."""
        ids = cell_ids.to(device=self.device, dtype=torch.long)
        grp = ids >> 2
        lane = ids & 3
        base = grp * 3
        max_b = int(self.cell_6bit_packed_u8.numel()) - 1
        b0 = self.cell_6bit_packed_u8[base.clamp(max=max_b)].to(torch.int32)
        b1 = self.cell_6bit_packed_u8[(base + 1).clamp(max=max_b)].to(torch.int32)
        b2 = self.cell_6bit_packed_u8[(base + 2).clamp(max=max_b)].to(torch.int32)
        c0 = b0 & 0x3F
        c1 = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
        c2 = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
        c3 = (b2 >> 2) & 0x3F
        out = torch.where(lane == 0, c0, torch.where(lane == 1, c1, torch.where(lane == 2, c2, c3)))
        return out.to(torch.uint8)

    def _write_6bit_codes(self, uniq_cell_ids: Tensor, new_codes_u8: Tensor) -> None:
        """O(|uniq_g|) race-free indexed write of 6-bit codes (zero full-slab GPU<->CPU copy!)."""
        if uniq_cell_ids.numel() == 0:
            return
        ids_l = uniq_cell_ids.detach().cpu().to(torch.long).tolist()
        codes_l = new_codes_u8.detach().cpu().to(torch.int32).tolist()
        max_b = int(self.cell_6bit_packed_u8.numel()) - 1
        by_grp: Dict[int, List[Tuple[int, int]]] = {}
        for cid, cv in zip(ids_l, codes_l):
            by_grp.setdefault(cid >> 2, []).append((cid & 3, cv & 0x3F))
        uniq_g = sorted(by_grp.keys())
        # Touch ONLY the <= 3 * len(uniq_g) modified bytes directly on device!
        byte_idx: List[int] = []
        for g in uniq_g:
            base = g * 3
            for off in range(3):
                if base + off <= max_b:
                    byte_idx.append(base + off)
        bi_t = torch.tensor(byte_idx, dtype=torch.long, device=self.device)
        sub_cpu = self.cell_6bit_packed_u8[bi_t].detach().cpu().tolist()
        pos_map = {b_i: k for k, b_i in enumerate(byte_idx)}
        for g in uniq_g:
            base = g * 3
            b0 = int(sub_cpu[pos_map[base]])
            b1 = int(sub_cpu[pos_map[base + 1]]) if (base + 1) in pos_map else 0
            b2 = int(sub_cpu[pos_map[base + 2]]) if (base + 2) in pos_map else 0
            c = [
                b0 & 0x3F,
                ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2),
                ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4),
                (b2 >> 2) & 0x3F,
            ]
            for lane, val in by_grp[g]:
                c[lane] = val
            sub_cpu[pos_map[base]] = c[0] | ((c[1] & 0x03) << 6)
            if (base + 1) in pos_map:
                sub_cpu[pos_map[base + 1]] = ((c[1] >> 2) & 0x0F) | ((c[2] & 0x0F) << 4)
            if (base + 2) in pos_map:
                sub_cpu[pos_map[base + 2]] = ((c[2] >> 4) & 0x03) | (c[3] << 2)
        self.cell_6bit_packed_u8[bi_t] = torch.tensor(sub_cpu, dtype=torch.uint8, device=self.device)

    def _unpack_cells(self, cell_ids: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        zones = (cell_ids // MICROZONE_SCALE_GROUP).clamp(0, int(self.zone_scales_fp16.shape[0]) - 1)
        sc = self.zone_scales_fp16[zones].float()  # (M, 4)
        if self.is_6bit:
            codes = self._read_6bit_codes(cell_ids).long()
            vals = self._lut33_f32[codes] * sc
            return vals[:, 0], vals[:, 1], vals[:, 2], vals[:, 3]
        raw = self.cell_nf4_u8[cell_ids]  # (M, 2) uint8
        lut = nf4_lut16_tensor(self.device)
        w_purk = lut[(raw[:, 0] & 0x0F).long()] * sc[:, 0]
        w_golgi = lut[((raw[:, 0] >> 4) & 0x0F).long()] * sc[:, 1]
        w_stell = lut[(raw[:, 1] & 0x0F).long()] * sc[:, 2]
        w_bask = lut[((raw[:, 1] >> 4) & 0x0F).long()] * sc[:, 3]
        return w_purk, w_golgi, w_stell, w_bask

    def _active_granule_ids(self, mossy_64: Tensor, top_m: int) -> Tuple[Tensor, Tensor]:
        m = max(4, min(12, int(top_m)))
        _, top_idx = torch.topk(mossy_64.abs(), k=m)
        s_idx, _ = torch.sort(top_idx)
        s_raw = mossy_64[s_idx]
        pos_t = _comb4_pos_table(m, self.device)
        tuples = s_idx[pos_t]
        g_ids = rank_4claw_tuple(tuples, validate=False)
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
        if self.is_6bit:
            cur_codes = self._read_6bit_codes(uniq_c)
            cur_vecs = decode_2sparse_4zone_6bit(cur_codes).float().to(self.device)
            w_cur = cur_vecs[:, 0] * sc_p
            # Keep fixed microzone scale (no neighbor crosstalk or LTD paralysis!) and apply
            # unbiased Philox stochastic ternary rounding over [-1, +1] preserving nnz <= 2.
            x_norm = ((w_cur + delta_agg) / sc_p).clamp(-1.0, 1.0)
            u = philox_2x32_uniform(x_norm.shape, device=self.device, step_seed=seed)
            z0_new = torch.where(
                x_norm >= 0.0,
                (u < x_norm).to(torch.float32),
                -(u < -x_norm).to(torch.float32),
            )
            # Never erase existing interneuron zones (z1, z2, z3) when inter_nnz >= 2.
            inter_nnz = (cur_vecs[:, 1:] != 0.0).sum(dim=-1)
            z0_new = torch.where(inter_nnz >= 2, torch.zeros_like(z0_new), z0_new)
            upd_vecs = cur_vecs.clone()
            upd_vecs[:, 0] = z0_new
            new_codes = encode_2sparse_4zone_6bit(upd_vecs)
            self._write_6bit_codes(uniq_c, new_codes)
            return float(raw_delta.abs().mean().item())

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
        cerebellum_mode: str = CEREBELLUM_MODE_NF4_2B,
    ) -> Dict[str, object]:
        """Verify memory fit from Phase-1 seed (`50M`) up to `69.03B` human cerebellum."""
        if cerebellum_mode not in VALID_CEREBELLUM_MODES:
            raise ValueError(f"Unknown cerebellum_mode {cerebellum_mode!r}.")
        n = int(n_cells)
        is_6b = cerebellum_mode == CEREBELLUM_MODE_SPARSE_TERNARY_6BIT
        cell_bytes = ((n * 3) + 3) // 4 if is_6b else n * BYTES_PER_CEREBELLAR_CELL
        b_per_cell: float = 0.75 if is_6b else float(BYTES_PER_CEREBELLAR_CELL)
        zone_count = (n + MICROZONE_SCALE_GROUP - 1) // MICROZONE_SCALE_GROUP
        zone_scale_bytes = zone_count * 4 * 2  # 4 x FP16 per microzone
        budget_bytes = int(warm_ram_gib_budget * (1024 ** 3))
        total_warm = cortical_warm_bytes + cell_bytes + zone_scale_bytes
        return {
            "n_cells": n,
            "cerebellum_mode": cerebellum_mode,
            "mossy_fibers": MOSSY_FIBERS_CANONICAL,
            "claws_per_granule": CLAWS_PER_GRANULE,
            "granule_4claw_patterns": GRANULE_4CLAW_PATTERNS,
            "mossy_weight_bytes": 0,
            "bytes_per_cell": b_per_cell,
            "cell_storage_bytes": cell_bytes,
            "cell_storage_gb": cell_bytes / 1e9,
            "cell_storage_gib": cell_bytes / (1024 ** 3),
            "zone_scale_bytes": zone_scale_bytes,
            "total_warm_bytes_with_cortex": total_warm,
            "warm_budget_bytes": budget_bytes,
            "fits_upgraded_pc2": total_warm <= budget_bytes,
        }
