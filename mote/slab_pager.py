# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Zero-dict flat VRAM <-> DDR <-> NVMe Multi-Tier Slab Pager (Sprint B2 / Gate B-02).

Features:
  - Flat `int32` page tables (`page_table_vram`, `page_table_warm`, `page_table_cold`,
    `vram_owner`, `vram_loaded_tick`, `mote_generation`, `last_touch_tick`) — zero Python dicts
  - Contiguous `(warm_ram_capacity_motes, 2560)` `uint8` slab (`pin_memory` when CUDA active)
  - Vectorized lossless `8,192 B <-> 2,560 B` pack/unpack preserving exact `<8HHHIBI` headers
  - Runtime CPU SIMD ISA guard (`AVX-512` on PC #1 9950X vs `AVX2` on PC #2 1950X)
  - Non-blocking `cudaMemcpyAsync` prefetch stream honoring `tau_dwell >= 10` ticks
  - Zero awake NVMe writes; sleep-epoch `2 MiB`-aligned CoW Merkle extent flushing w/ quota guard
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from mote.column_engine import SparseMoteColumnPool
from mote.column_spec import (
    MOTE_QUIESCENT_BYTES,
    MOTE_V2_ACTIVE_BYTES,
    MOTE_V2_QUIESCENT_BYTES,
    MOTE_V3_QUIESCENT_BYTES,
    TILE_FORMAT_V1,
    TILE_FORMAT_V2_FULL_NF4_86B,
    TILE_FORMAT_V2_POST_FP32,
    TILE_FORMAT_V3_GENOMIC_TERNARY,
    TILE_FORMAT_V3_HYBRID_PFC_NF4,
    VALID_TILE_FORMATS,
)
from mote.holon_store import EXTENT_ALIGN_BYTES, CoWMerkleCartridgeStore
from mote.nf4 import (
    FP16_MIN_NORMAL,
    AwakePlasticityOverlay,
    genomic_w_dna_prior,
    nf4_lut16_tensor,
    pack_base3_6tap_10bit,
    pack_mote_taps_nf4_u32,
    pack_spinors_nf3_384b,
    ternary_deadzone_snap,
    unpack_base3_6tap_10bit,
    unpack_mote_taps_nf4_u32,
    unpack_spinors_nf3_384b,
)

# Cold 2 MiB extent framing:
#   v1: 512 B header +   819 * 2,560 B = 2,097,152 B (1,536 B slack)
#   v2: 512 B header + 1,365 * 1,536 B = 2,097,152 B exact (0 wasted bytes!)
#   v3: 512 B header + 2,730 *   768 B = 2,097,152 B exact (0 wasted bytes!)
COLD_EXTENT_HEADER_BYTES = 512
MOTES_PER_COLD_EXTENT = (EXTENT_ALIGN_BYTES - COLD_EXTENT_HEADER_BYTES) // MOTE_QUIESCENT_BYTES  # 819
MOTES_PER_COLD_EXTENT_V2 = (EXTENT_ALIGN_BYTES - COLD_EXTENT_HEADER_BYTES) // MOTE_V2_QUIESCENT_BYTES  # 1,365
MOTES_PER_COLD_EXTENT_V3 = (EXTENT_ALIGN_BYTES - COLD_EXTENT_HEADER_BYTES) // MOTE_V3_QUIESCENT_BYTES  # 2,730
_EXTENT_HDR_STRUCT = struct.Struct("<4sIII")
_EXTENT_MAGIC = b"MTPG"
_V2_QUIESCENT_MAGIC = 0xB6
_V2_ACTIVE_MAGIC = 0xC4
_V3_GENOMIC_MAGIC = 0xD3

# High-value executive / episodic / workspace areas kept in 1,536 B NF4 inside v3_hybrid_pfc_nf4
HYBRID_PFC_HPC_GNW_AREA_IDS: frozenset[int] = frozenset(
    {
        11,  # FEF
        22, 23, 24,  # BA45, BA44_Broca, IFS_GODIVA
        30, 31, 32, 33, 34, 35, 36, 37,  # DLPFC_BA46/9, FPC, preSMA, rIFC, dACC, OFC, vmPFC
        41, 43,  # mPFC_dmn, Claustrum_GNW
        44, 45, 46, 47, 48, 49,  # LEC, MEC, DG, CA3, CA1_btsp, Subiculum
        55,  # Thal_Pulvinar_MD
    }
)


def is_hybrid_nf4_area(area_id: int) -> bool:
    """Return True if `area_id` stays in 1,536 B NF4 inside `v3_hybrid_pfc_nf4` unified slabs."""
    return (int(area_id) & 63) in HYBRID_PFC_HPC_GNW_AREA_IDS


def encode_cold_extent_ref(
    page_id: int,
    r_idx: int,
    slots_per_extent: int = MOTES_PER_COLD_EXTENT,
) -> int:
    """Encode `(page_id, r_idx)` into a signed int32 cold table slot (reserving -1 as empty).

    Uses full 32-bit unsigned range `[0, 0xFFFFFFFE]` mapped via two's-complement into `int32`,
    scaling cleanly to `4,294,967,294` Motes (`1,099.5B` neurons > `900B` neurons) while keeping
    all refs `< 2^31` identical to `page_id * slots_per_extent + r_idx`.
    """
    pid = int(page_id)
    r = int(r_idx)
    spe = int(slots_per_extent)
    if spe <= 0:
        raise ValueError(f"slots_per_extent must be positive, got {spe}.")
    if pid < 0:
        raise ValueError(f"page_id must be non-negative, got {pid}.")
    if not (0 <= r < spe):
        raise ValueError(f"r_idx {r} out of range [0, {spe}).")
    linear = pid * spe + r
    if linear >= 0xFFFFFFFF:
        raise OverflowError(
            f"Cold extent reference {linear} overflows 32-bit sentinel range [0, 0xFFFFFFFE]."
        )
    return linear if linear < 0x80000000 else linear - 0x100000000


def decode_cold_extent_ref(
    raw_i32: int,
    slots_per_extent: int = MOTES_PER_COLD_EXTENT,
) -> Tuple[int, int]:
    """Decode signed int32 cold table ref back to `(page_id, r_idx)`."""
    spe = int(slots_per_extent)
    if spe <= 0:
        raise ValueError(f"slots_per_extent must be positive, got {spe}.")
    val = int(raw_i32)
    if val == -1:
        raise KeyError("Cold extent reference is empty sentinel (-1).")
    if not (-0x80000000 <= val <= 0x7FFFFFFF):
        raise OverflowError(f"raw_i32 {val} outside signed 32-bit integer range.")
    u32 = val & 0xFFFFFFFF
    return u32 // spe, u32 % spe

# 128 B quiescent header layout matching `mote/pkm_router.py`:
#   [0:16]  8 x float16 scales
#   [16:18] float16 w_out_scale_fp16
#   [18:20] float16 omega_mean_fp16
#   [20:24] uint32 area_id
#   [24:25] uint8 archetype
#   [25:29] uint32 generation
#   [29:31] uint16 omega_min_fp16
#   [31:33] uint16 omega_span_fp16
#   [33:34] uint8  ahp_mask_u8
#   [34:35] uint8  omega_pack_magic (0xA5 when [2176:2560] carries 256 x 12-bit omega spectrum)
#   [35:128] zero reserved
_MOTE_HDR_STRUCT = struct.Struct("<8HHHIBIHHBB")
_OMEGA_PACK_MAGIC = 0xA5


def detect_host_simd_isa() -> str:
    """Detect host CPU SIMD tier for PC #1 (AVX-512) vs PC #2 (AVX2/FMA) safety."""
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return "SCALAR"
    try:
        text = cpuinfo.read_text(encoding="utf-8", errors="ignore").lower()
    except OSError:
        return "SCALAR"
    if "avx512f" in text and "avx512bw" in text:
        return "AVX-512"
    if "avx2" in text:
        return "AVX2"
    return "SCALAR"


def _pack_omega_256x12b(omega_bx256: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Vectorized pack of (B, 256) float32 omega spectra into (B, 384) uint8 (12 bits/spinor)."""
    om = torch.nan_to_num(
        omega_bx256.detach().float().cpu().reshape(-1, 256),
        nan=0.0,
        posinf=65504.0,
        neginf=-65504.0,
    )
    b = int(om.shape[0])
    om_min = om.amin(dim=-1).clamp(min=-65504.0, max=65504.0)
    om_span = (om.amax(dim=-1) - om_min).clamp(min=1e-6, max=65504.0)
    # Match quantized fp16 metadata values exactly for reconstruction fidelity
    om_min_f16 = om_min.to(torch.float16)
    om_span_f16 = om_span.to(torch.float16)
    om_min_q = om_min_f16.float().unsqueeze(-1)
    om_span_q = om_span_f16.float().clamp_min(1e-6).unsqueeze(-1)
    q12 = torch.clamp(((om - om_min_q) / om_span_q * 4095.0).round(), 0, 4095).to(torch.int32)
    even = q12[:, 0::2]
    odd = q12[:, 1::2]
    out = torch.empty((b, 384), dtype=torch.uint8)
    out[:, 0::3] = (even & 0xFF).to(torch.uint8)
    out[:, 1::3] = (((even >> 8) & 0x0F) | ((odd & 0x0F) << 4)).to(torch.uint8)
    out[:, 2::3] = ((odd >> 4) & 0xFF).to(torch.uint8)
    return out, om_min_f16, om_span_f16


def _unpack_omega_256x12b(tail_bx384: Tensor, om_min_fp16: Tensor, om_span_fp16: Tensor) -> Tensor:
    """Vectorized unpack of (B, 384) uint8 12-bit packed omega spectra -> (B, 256) float32."""
    b = int(tail_bx384.shape[0])
    b0 = tail_bx384[:, 0::3].to(torch.int32)
    b1 = tail_bx384[:, 1::3].to(torch.int32)
    b2 = tail_bx384[:, 2::3].to(torch.int32)
    even = b0 | ((b1 & 0x0F) << 8)
    odd = ((b1 >> 4) & 0x0F) | (b2 << 4)
    q12 = torch.stack([even, odd], dim=-1).reshape(b, 256).float() * (1.0 / 4095.0)
    return om_min_fp16.float().unsqueeze(-1) + q12 * om_span_fp16.float().unsqueeze(-1)


def _row_bytes_dev(t: Tensor, b: int, dtype: torch.dtype, cols: int, width_b: int, device: torch.device) -> Tensor:
    """Force stride(-1) == 1 on target device even on (1, 1) strided views before byte view."""
    x = t.detach().to(device=device, dtype=dtype).reshape(b, cols).clone(memory_format=torch.contiguous_format)
    if x.stride(-1) != 1:
        buf = torch.empty((b, cols), dtype=dtype, device=device)
        buf.copy_(x)
        x = buf
    return x.view(torch.uint8).reshape(b, width_b)


def _row_bytes_cpu(t: Tensor, b: int, dtype: torch.dtype, cols: int, width_b: int) -> Tensor:
    """Force stride(-1) == 1 even on (1, 1) strided views before byte reinterpretation."""
    return _row_bytes_dev(t, b, dtype, cols, width_b, torch.device("cpu"))


def pack_mote_batch_to_2560b(
    *,
    psi_bx256x4: Tensor,
    scales_bx8_fp16: Tensor,
    w_out_scale_b_fp16: Tensor,
    omega_mean_b: Tensor,
    area_id_b: Tensor,
    archetype_b: Tensor,
    generation_b: Tensor,
    nf4_taps_bx256_i32: Tensor,
    omega_bx256: Optional[Tensor] = None,
    ahp_mask_b: Optional[Tensor] = None,
) -> Tensor:
    """Vectorized pack of B active Motes into contiguous `(B, 2560)` `uint8` quiescent rows."""
    b = int(psi_bx256x4.shape[0])
    out = torch.zeros((b, MOTE_QUIESCENT_BYTES), dtype=torch.uint8)
    if b == 0:
        return out

    psi_q = (
        torch.clamp((psi_bx256x4.detach().float().cpu().reshape(b, 1024) * 127.0).round(), -127, 127)
        .to(torch.int8)
        .view(torch.uint8)
    )
    out[:, :1024] = psi_q

    if omega_bx256 is not None:
        om_full = omega_bx256.detach().float().cpu().reshape(b, 256)
    else:
        om_full = omega_mean_b.detach().float().cpu().reshape(b, 1).expand(b, 256)
    tail_384, om_min_f16, om_span_f16 = _pack_omega_256x12b(om_full)
    out[:, 2176:2560] = tail_384

    ahp_u8 = (
        ahp_mask_b.detach().cpu().to(torch.uint8).reshape(b)
        if ahp_mask_b is not None
        else torch.zeros((b,), dtype=torch.uint8)
    )

    # Vectorized header assembly (stride-1 safe even on sliced views!)
    hdr = out[:, 1024:1152]
    hdr[:, 0:16] = _row_bytes_cpu(scales_bx8_fp16, b, torch.float16, 8, 16)
    hdr[:, 16:18] = _row_bytes_cpu(w_out_scale_b_fp16, b, torch.float16, 1, 2)
    hdr[:, 18:20] = _row_bytes_cpu(omega_mean_b, b, torch.float16, 1, 2)
    hdr[:, 20:24] = _row_bytes_cpu(area_id_b, b, torch.int32, 1, 4)
    hdr[:, 24] = archetype_b.detach().cpu().to(torch.uint8).reshape(b)
    hdr[:, 25:29] = _row_bytes_cpu(generation_b, b, torch.int32, 1, 4)
    hdr[:, 29:31] = _row_bytes_cpu(om_min_f16, b, torch.float16, 1, 2)
    hdr[:, 31:33] = _row_bytes_cpu(om_span_f16, b, torch.float16, 1, 2)
    hdr[:, 33] = ahp_u8
    hdr[:, 34] = _OMEGA_PACK_MAGIC

    # Pack (B, 256) int32 taps (1,024 B) in [1152:2176]; [2176:2560] stores 256x12-bit omega!
    taps_u8 = _row_bytes_cpu(nf4_taps_bx256_i32, b, torch.int32, 256, 1024)
    out[:, 1152:2176] = taps_u8
    return out


def unpack_mote_batch_from_2560b(rows_bx2560_u8: Tensor) -> Dict[str, Tensor]:
    """Vectorized unpack of `(B, 2560)` `uint8` quiescent rows back into active Mote fields."""
    if rows_bx2560_u8.dim() != 2 or int(rows_bx2560_u8.shape[1]) != MOTE_QUIESCENT_BYTES:
        raise ValueError(f"Expected (B, {MOTE_QUIESCENT_BYTES}) uint8 tensor, got {tuple(rows_bx2560_u8.shape)}.")
    raw = rows_bx2560_u8.detach().cpu().contiguous()
    b = int(raw.shape[0])
    psi = raw[:, :1024].view(torch.int8).float().reshape(b, 256, 4) * (1.0 / 127.0)

    hdr = raw[:, 1024:1152].contiguous()
    sc_f16 = hdr[:, 0:16].clone().view(torch.float16).reshape(b, 8)
    wo_f16 = hdr[:, 16:18].clone().view(torch.float16).reshape(b)
    om_mean_f16 = hdr[:, 18:20].clone().view(torch.float16).reshape(b)
    area_i32 = hdr[:, 20:24].clone().view(torch.int32).reshape(b) & 0x7FFFFFFF
    arch_u8 = hdr[:, 24].clone()
    gen_i32 = hdr[:, 25:29].clone().view(torch.int32).reshape(b) & 0x7FFFFFFF
    om_min_f16 = hdr[:, 29:31].clone().view(torch.float16).reshape(b)
    om_span_f16 = hdr[:, 31:33].clone().view(torch.float16).reshape(b)
    ahp_u8 = hdr[:, 33].clone()
    has_packed_om = hdr[:, 34] == _OMEGA_PACK_MAGIC

    om_256 = _unpack_omega_256x12b(raw[:, 2176:2560].contiguous(), om_min_f16, om_span_f16)
    legacy_mask = ~has_packed_om
    if bool(legacy_mask.any().item()):
        om_256 = torch.where(
            legacy_mask.unsqueeze(-1),
            om_mean_f16.float().unsqueeze(-1).expand(b, 256),
            om_256,
        )

    taps_i32 = raw[:, 1152:2176].contiguous().view(torch.int32).view(b, 256).clone()
    return {
        "psi": psi,
        "scales_fp16": sc_f16,
        "w_out_scale_fp16": wo_f16,
        "omega_mean": om_mean_f16.float(),
        "omega_256": om_256,
        "area_id": area_i32,
        "archetype": arch_u8,
        "generation": gen_i32,
        "ahp_mask": ahp_u8,
        "nf4_taps_u32": taps_i32,
    }


def _pack_u6_256(omega_bx256: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
    """Vectorized pack of (B, 256) float32 omega into (B, 192) uint8 (6 bits/spinor)."""
    om = torch.nan_to_num(
        omega_bx256.detach().float().cpu().reshape(-1, 256),
        nan=0.0,
        posinf=65504.0,
        neginf=-65504.0,
    )
    b = int(om.shape[0])
    om_min = om.amin(dim=-1).clamp(min=-65504.0, max=65504.0)
    om_span = (om.amax(dim=-1) - om_min).clamp(min=1e-6, max=65504.0)
    om_min_f16 = om_min.to(torch.float16)
    om_span_f16 = om_span.to(torch.float16)
    om_min_q = om_min_f16.float().unsqueeze(-1)
    om_span_q = om_span_f16.float().clamp_min(1e-6).unsqueeze(-1)
    q6 = torch.clamp(((om - om_min_q) / om_span_q * 63.0).round(), 0, 63).to(torch.int32).view(b, 64, 4)
    p0, p1, p2, p3 = q6[:, :, 0], q6[:, :, 1], q6[:, :, 2], q6[:, :, 3]
    out = torch.empty((b, 192), dtype=torch.uint8)
    out[:, 0::3] = (p0 | ((p1 & 0x03) << 6)).to(torch.uint8)
    out[:, 1::3] = (((p1 >> 2) & 0x0F) | ((p2 & 0x0F) << 4)).to(torch.uint8)
    out[:, 2::3] = (((p2 >> 4) & 0x03) | (p3 << 2)).to(torch.uint8)
    return out, om_min_f16, om_span_f16


def _unpack_u6_256(buf_bx192: Tensor, om_min_fp16: Tensor, om_span_fp16: Tensor) -> Tensor:
    """Vectorized unpack of (B, 192) uint8 6-bit d_omega back to (B, 256) float32."""
    b = int(buf_bx192.shape[0])
    b0 = buf_bx192[:, 0::3].to(torch.int32)
    b1 = buf_bx192[:, 1::3].to(torch.int32)
    b2 = buf_bx192[:, 2::3].to(torch.int32)
    p0 = b0 & 0x3F
    p1 = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
    p2 = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
    p3 = (b2 >> 2) & 0x3F
    q6 = torch.stack([p0, p1, p2, p3], dim=-1).reshape(b, 256).float() * (1.0 / 63.0)
    return om_min_fp16.float().unsqueeze(-1) + q6 * om_span_fp16.float().unsqueeze(-1)


def pack_mote_batch_to_1536b_v2(
    *,
    psi_bx256x4: Tensor,
    scales_bx8_fp16: Tensor,
    w_out_scale_b_fp16: Tensor,
    omega_bx256: Tensor,
    area_id_b: Tensor,
    archetype_b: Tensor,
    generation_b: Tensor,
    nf4_taps_bx256_i32: Tensor,
    ahp_mask_b: Optional[Tensor] = None,
    moose_u_bx4_bf16: Optional[Tensor] = None,
    moose_f_b_fp16: Optional[Tensor] = None,
    two_o_code_b: Optional[Tensor] = None,
) -> Tensor:
    """Vectorized pack of B v2 Motes into exact `(B, 1536)` `uint8` lossless warm rows.

    Layout (exact 1,536 B = 6 B/neuron):
      [0:512]     512 B  256 x 16-bit spinors (4 x 4-bit NF4 normalized by warp FP16 psi_scales)
      [512:1280]  768 B  bit-exact 256 x 24-bit (3 B/spinor) 6 x NF4 taps (0-bit loss!)
      [1280:1472] 192 B  256 x 6-bit d_omega spectrum
      [1472:1536]  64 B  aligned header (scales, meta, psi_scales, Moose U/f, two_o_code)
    """
    b = int(psi_bx256x4.shape[0])
    out = torch.zeros((b, MOTE_V2_QUIESCENT_BYTES), dtype=torch.uint8)
    if b == 0:
        return out

    from mote.nf4 import _nf4_mid15_tensor

    psi_f = torch.nan_to_num(
        psi_bx256x4.detach().float().cpu().reshape(b, 8, 32, 4),
        nan=0.0,
        posinf=65504.0,
        neginf=-65504.0,
    )
    psi_absmax = psi_f.abs().amax(dim=(2, 3)).clamp(min=FP16_MIN_NORMAL, max=65504.0)
    psi_scales_fp16 = psi_absmax.to(torch.float16)
    safe_ps = psi_scales_fp16.float().view(b, 8, 1, 1)
    psi_norm = torch.clamp(psi_f / safe_ps, -1.0, 1.0)
    # Fast O(log 16) bucketize quantization (replaces 5D (B,8,32,4,16) argmin broadcast!).
    thr = _nf4_mid15_tensor("cpu")
    nib4 = torch.bucketize(psi_norm, thr, right=False).to(torch.int32).view(b, 256, 4)
    b_lo = (nib4[:, :, 0] | (nib4[:, :, 1] << 4)).to(torch.uint8)
    b_hi = (nib4[:, :, 2] | (nib4[:, :, 3] << 4)).to(torch.uint8)
    out[:, 0:512:2] = b_lo
    out[:, 1:512:2] = b_hi

    # Bit-exact 24-bit 6 x NF4 taps (768 B)
    taps = nf4_taps_bx256_i32.detach().cpu().to(torch.int32).reshape(b, 256) & 0xFFFFFF
    out[:, 512:1280:3] = (taps & 0xFF).to(torch.uint8)
    out[:, 513:1280:3] = ((taps >> 8) & 0xFF).to(torch.uint8)
    out[:, 514:1280:3] = ((taps >> 16) & 0xFF).to(torch.uint8)

    # 6-bit d_omega (192 B)
    om_full = omega_bx256.detach().float().cpu().reshape(b, 256)
    om_u6, om_min_f16, om_span_f16 = _pack_u6_256(om_full)
    out[:, 1280:1472] = om_u6

    def _row_bytes(t: Tensor, dtype: torch.dtype, cols: int, width_b: int) -> Tensor:
        # clone(contiguous_format) guarantees stride(-1) == 1 even when shape is (1, 1)
        # (PyTorch treats size-1 dims with stride > 1 as contiguous, making .contiguous() a no-op!).
        x = t.detach().cpu().to(dtype).reshape(b, cols).clone(memory_format=torch.contiguous_format)
        if x.stride(-1) != 1:
            buf = torch.empty((b, cols), dtype=dtype)
            buf.copy_(x)
            x = buf
        return x.view(torch.uint8).reshape(b, width_b)

    # 64 B header at [1472:1536]
    hdr = out[:, 1472:1536]
    hdr[:, 0:16] = _row_bytes(scales_bx8_fp16, torch.float16, 8, 16)
    hdr[:, 16:18] = _row_bytes(w_out_scale_b_fp16, torch.float16, 1, 2)
    hdr[:, 18:20] = _row_bytes(om_full.mean(dim=-1), torch.float16, 1, 2)
    hdr[:, 20:24] = _row_bytes(area_id_b, torch.int32, 1, 4)
    hdr[:, 24:28] = _row_bytes(generation_b, torch.int32, 1, 4)
    hdr[:, 28:30] = _row_bytes(om_min_f16, torch.float16, 1, 2)
    hdr[:, 30:32] = _row_bytes(om_span_f16, torch.float16, 1, 2)
    hdr[:, 32:48] = _row_bytes(psi_scales_fp16, torch.float16, 8, 16)
    if moose_u_bx4_bf16 is not None:
        hdr[:, 48:56] = _row_bytes(moose_u_bx4_bf16, torch.bfloat16, 4, 8)
    else:
        ident = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.bfloat16).unsqueeze(0).expand(b, 4).contiguous()
        hdr[:, 48:56] = ident.view(torch.uint8).reshape(b, 8)
    if moose_f_b_fp16 is not None:
        hdr[:, 56:58] = _row_bytes(moose_f_b_fp16, torch.float16, 1, 2)
    else:
        hdr[:, 56:58] = torch.ones((b, 1), dtype=torch.float16).view(torch.uint8).reshape(b, 2)
    hdr[:, 58] = archetype_b.detach().cpu().to(torch.uint8).reshape(b)
    hdr[:, 59] = (
        ahp_mask_b.detach().cpu().to(torch.uint8).reshape(b)
        if ahp_mask_b is not None
        else torch.zeros((b,), dtype=torch.uint8)
    )
    hdr[:, 60] = _V2_QUIESCENT_MAGIC
    hdr[:, 61] = (
        two_o_code_b.detach().cpu().to(torch.uint8).reshape(b)
        if two_o_code_b is not None
        else torch.zeros((b,), dtype=torch.uint8)
    )
    return out


def unpack_mote_batch_from_1536b_v2(rows_bx1536_u8: Tensor) -> Dict[str, Tensor]:
    """Device-native vectorized unpack of `(B, 1536)` `uint8` v2 lossless warm rows back into active fields."""
    if rows_bx1536_u8.dim() != 2 or int(rows_bx1536_u8.shape[1]) != MOTE_V2_QUIESCENT_BYTES:
        raise ValueError(f"Expected (B, {MOTE_V2_QUIESCENT_BYTES}) uint8 tensor, got {tuple(rows_bx1536_u8.shape)}.")
    raw = rows_bx1536_u8.detach().contiguous()
    dev = raw.device
    b = int(raw.shape[0])
    hdr = raw[:, 1472:1536].contiguous()
    if b > 0 and not bool((hdr[:, 60] == _V2_QUIESCENT_MAGIC).all().item()):
        raise ValueError("Invalid v2 quiescent tile magic byte (expected 0xB6).")

    sc_f16 = hdr[:, 0:16].clone().view(torch.float16).reshape(b, 8)
    wo_f16 = hdr[:, 16:18].clone().view(torch.float16).reshape(b)
    om_mean_f16 = hdr[:, 18:20].clone().view(torch.float16).reshape(b)
    area_i32 = hdr[:, 20:24].clone().view(torch.int32).reshape(b)
    gen_i32 = hdr[:, 24:28].clone().view(torch.int32).reshape(b)
    om_min_f16 = hdr[:, 28:30].clone().view(torch.float16).reshape(b)
    om_span_f16 = hdr[:, 30:32].clone().view(torch.float16).reshape(b)
    psi_sc_f16 = hdr[:, 32:48].clone().view(torch.float16).reshape(b, 8)
    moose_u_bf16 = hdr[:, 48:56].clone().view(torch.bfloat16).reshape(b, 4)
    moose_f_f16 = hdr[:, 56:58].clone().view(torch.float16).reshape(b)
    arch_u8 = hdr[:, 58].clone()
    ahp_u8 = hdr[:, 59].clone()
    two_o_u8 = hdr[:, 61].clone()

    lut = nf4_lut16_tensor(dev)
    b_lo = raw[:, 0:512:2].to(torch.long)
    b_hi = raw[:, 1:512:2].to(torch.long)
    n0, n1 = b_lo & 0xF, (b_lo >> 4) & 0xF
    n2, n3 = b_hi & 0xF, (b_hi >> 4) & 0xF
    psi_norm = torch.stack([lut[n0], lut[n1], lut[n2], lut[n3]], dim=-1).view(b, 8, 32, 4)
    psi = (psi_norm * psi_sc_f16.float().view(b, 8, 1, 1)).reshape(b, 256, 4)

    t0 = raw[:, 512:1280:3].to(torch.int32)
    t1 = raw[:, 513:1280:3].to(torch.int32)
    t2 = raw[:, 514:1280:3].to(torch.int32)
    taps_i32 = (t0 | (t1 << 8) | (t2 << 16)) & 0xFFFFFF

    om_256 = _unpack_u6_256(raw[:, 1280:1472].contiguous(), om_min_f16, om_span_f16)
    if b > 0:
        d_om_u8 = torch.clamp(
            ((om_256 - om_min_f16.float().unsqueeze(-1)) / om_span_f16.float().clamp_min(1e-6).unsqueeze(-1) * 255.0).round(),
            0,
            255,
        ).to(torch.int32)
        nf4_domega_u32 = taps_i32 | (d_om_u8 << 24)
    else:
        d_om_u8 = torch.empty((0, 256), dtype=torch.int32, device=dev)
        nf4_domega_u32 = torch.empty((0, 256), dtype=torch.int32, device=dev)
    return {
        "psi": psi,
        "scales_fp16": sc_f16,
        "w_out_scale_fp16": wo_f16,
        "omega_mean": om_mean_f16.float(),
        "omega_256": om_256,
        "om_min_fp16": om_min_f16,
        "om_span_fp16": om_span_f16,
        "area_id": area_i32,
        "archetype": arch_u8,
        "generation": gen_i32,
        "ahp_mask": ahp_u8,
        "nf4_taps_u32": taps_i32,
        "d_omega_u8": d_om_u8,
        "nf4_domega_u32": nf4_domega_u32,
        "moose_u_bf16": moose_u_bf16,
        "moose_f_fp16": moose_f_f16,
        "two_o_code": two_o_u8,
    }


def pack_mote_batch_to_4096b_v2(
    *,
    psi_bx256x4_bf16: Tensor,
    nf4_taps_bx256_i32: Tensor,
    omega_bx256: Tensor,
    scales_bx8_fp16: Tensor,
    w_out_scale_b_fp16: Tensor,
    area_id_b: Tensor,
    archetype_b: Tensor,
    generation_b: Tensor,
    ahp_mask_b: Optional[Tensor] = None,
    moose_u_bx4_bf16: Optional[Tensor] = None,
    moose_f_b_fp16: Optional[Tensor] = None,
) -> Tensor:
    """Pack B active v2 Motes into exact `(B, 4096)` `uint8` rows (16 B/neuron).

    Layout:
      [0:2048]    2,048 B  256 x BF16x4 psi
      [2048:3072] 1,024 B  256 x uint32 (bits 0..23: lossless 6xNF4, bits 24..31: 8-bit d_omega)
      [3072:4096] 1,024 B  FP16 scales, meta & Moose links
    """
    b = int(psi_bx256x4_bf16.shape[0])
    out = torch.zeros((b, MOTE_V2_ACTIVE_BYTES), dtype=torch.uint8)
    if b == 0:
        return out
    psi_bf = psi_bx256x4_bf16.detach().cpu().to(torch.bfloat16).reshape(b, 256, 4).contiguous()
    out[:, :2048] = psi_bf.view(torch.uint8).reshape(b, 2048)

    om = torch.nan_to_num(
        omega_bx256.detach().float().cpu().reshape(b, 256),
        nan=0.0,
        posinf=65504.0,
        neginf=-65504.0,
    )
    om_min_f16 = om.amin(dim=-1).clamp(min=-65504.0, max=65504.0).to(torch.float16)
    om_span_f16 = (om.amax(dim=-1) - om.amin(dim=-1)).clamp(min=1e-6, max=65504.0).to(torch.float16)
    d_om_u8 = torch.clamp(
        ((om - om_min_f16.float().unsqueeze(-1)) / om_span_f16.float().clamp_min(1e-6).unsqueeze(-1) * 255.0).round(),
        0,
        255,
    ).to(torch.int32)
    taps = nf4_taps_bx256_i32.detach().cpu().to(torch.int32).reshape(b, 256) & 0xFFFFFF
    packed_w = taps | (d_om_u8 << 24)
    out[:, 2048:3072] = packed_w.view(torch.uint8).reshape(b, 1024)

    meta = out[:, 3072:4096]
    meta[:, 0:16] = _row_bytes_cpu(scales_bx8_fp16, b, torch.float16, 8, 16)
    meta[:, 16:18] = _row_bytes_cpu(w_out_scale_b_fp16, b, torch.float16, 1, 2)
    meta[:, 18:20] = _row_bytes_cpu(om_min_f16, b, torch.float16, 1, 2)
    meta[:, 20:22] = _row_bytes_cpu(om_span_f16, b, torch.float16, 1, 2)
    # 2-byte pad at [22:24] keeps moose_u_bf16 8-byte aligned at offset 24 (matches scales_meta_fp16[:, 12:16]).
    if moose_u_bx4_bf16 is not None:
        meta[:, 24:32] = _row_bytes_cpu(moose_u_bx4_bf16, b, torch.bfloat16, 4, 8)
    else:
        ident = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.bfloat16).unsqueeze(0).expand(b, 4).contiguous()
        meta[:, 24:32] = ident.view(torch.uint8).reshape(b, 8)
    if moose_f_b_fp16 is not None:
        meta[:, 32:34] = _row_bytes_cpu(moose_f_b_fp16, b, torch.float16, 1, 2)
    else:
        meta[:, 32:34] = torch.ones((b, 1), dtype=torch.float16).view(torch.uint8).reshape(b, 2)
    meta[:, 36:40] = _row_bytes_cpu(area_id_b, b, torch.int32, 1, 4)
    meta[:, 40:44] = _row_bytes_cpu(generation_b, b, torch.int32, 1, 4)
    meta[:, 44] = archetype_b.detach().cpu().to(torch.uint8).reshape(b)
    meta[:, 45] = (
        ahp_mask_b.detach().cpu().to(torch.uint8).reshape(b)
        if ahp_mask_b is not None
        else torch.zeros((b,), dtype=torch.uint8)
    )
    meta[:, 46] = _V2_ACTIVE_MAGIC
    return out


def unpack_mote_batch_from_4096b_v2(rows_bx4096_u8: Tensor) -> Dict[str, Tensor]:
    """Unpack `(B, 4096)` `uint8` v2 active tiles back into structured tensors."""
    if rows_bx4096_u8.dim() != 2 or int(rows_bx4096_u8.shape[1]) != MOTE_V2_ACTIVE_BYTES:
        raise ValueError(f"Expected (B, {MOTE_V2_ACTIVE_BYTES}) uint8 tensor, got {tuple(rows_bx4096_u8.shape)}.")
    raw = rows_bx4096_u8.detach().cpu().contiguous()
    b = int(raw.shape[0])
    meta = raw[:, 3072:4096].contiguous()
    if b > 0 and not bool((meta[:, 46] == _V2_ACTIVE_MAGIC).all().item()):
        raise ValueError("Invalid v2 active tile magic byte (expected 0xC4).")
    psi_bf = raw[:, :2048].contiguous().clone().view(torch.bfloat16).reshape(b, 256, 4)
    packed_w = raw[:, 2048:3072].contiguous().clone().view(torch.int32).reshape(b, 256)
    taps_i32 = packed_w & 0xFFFFFF
    d_om_u8 = (packed_w >> 24) & 0xFF
    om_min_f16 = meta[:, 18:20].clone().view(torch.float16).reshape(b)
    om_span_f16 = meta[:, 20:22].clone().view(torch.float16).reshape(b)
    om_256 = om_min_f16.float().unsqueeze(-1) + (d_om_u8.float() / 255.0) * om_span_f16.float().unsqueeze(-1)
    return {
        "psi_bf16": psi_bf,
        "nf4_domega_u32": packed_w,
        "nf4_taps_u32": taps_i32,
        "d_omega_u8": d_om_u8,
        "omega_256": om_256,
        "scales_fp16": meta[:, 0:16].clone().view(torch.float16).reshape(b, 8),
        "w_out_scale_fp16": meta[:, 16:18].clone().view(torch.float16).reshape(b),
        "om_min_fp16": om_min_f16,
        "om_span_fp16": om_span_f16,
        "moose_u_bf16": meta[:, 24:32].clone().view(torch.bfloat16).reshape(b, 4),
        "moose_f_fp16": meta[:, 32:34].clone().view(torch.float16).reshape(b),
        "area_id": meta[:, 36:40].clone().view(torch.int32).reshape(b),
        "generation": meta[:, 40:44].clone().view(torch.int32).reshape(b),
        "archetype": meta[:, 44].clone(),
        "ahp_mask": meta[:, 45].clone(),
    }


def pack_mote_batch_to_768b_v3(
    *,
    psi_bx256x4: Tensor,
    area_id_b: Tensor,
    archetype_b: Tensor,
    generation_b: Tensor,
    w_out_scale_b_fp16: Tensor,
    omega_bx256: Tensor,
    scales_bx8_fp16: Optional[Tensor] = None,
    nf4_taps_bx256_i32: Optional[Tensor] = None,
    weights_bx256x6: Optional[Tensor] = None,
    ternary_deltas_bx256x6: Optional[Tensor] = None,
    alpha_scales_bx8_fp16: Optional[Tensor] = None,
    ternary_tau: Optional[float] = None,
    ahp_mask_b: Optional[Tensor] = None,
    moose_u_bx4_bf16: Optional[Tensor] = None,
    moose_f_b_fp16: Optional[Tensor] = None,
    two_o_code_b: Optional[Tensor] = None,
) -> Tensor:
    """Device-native vectorized pack of B v3 Genomic-Ternary Motes into `(B, 768)` `uint8` (`3.0 B/n`).

    Layout (exact 768 B = 320 + 384 + 64, packing 2,730 Motes + 512 B header = 2 MiB exact):
      [0:320]   320 B  base-3 6-tap 10-bit ternary plastic deltas over 0 B Philox w_DNA prior
      [320:704] 384 B  4 x NF3 resting spinors (12 bits/n, cos > 0.985)
      [704:768]  64 B  header (alpha_scales, psi_scales, w_out_scale, om_min/span, Moose U/f,
                       generation, 8x per-warp d_omega, magic=0xD3, two_o_code, area_id, flags)
    """
    dev = psi_bx256x4.device
    b = int(psi_bx256x4.shape[0])
    out = torch.zeros((b, MOTE_V3_QUIESCENT_BYTES), dtype=torch.uint8, device=dev)
    if b == 0:
        return out

    area_i32 = area_id_b.detach().to(device=dev, dtype=torch.int32).reshape(b)
    arch_u8 = archetype_b.detach().to(device=dev, dtype=torch.uint8).reshape(b)

    if ternary_deltas_bx256x6 is not None:
        t_del = ternary_deltas_bx256x6.detach().to(device=dev, dtype=torch.int8).reshape(b, 256, 6)
        if alpha_scales_bx8_fp16 is not None:
            alpha_fp16 = alpha_scales_bx8_fp16.detach().to(device=dev, dtype=torch.float16).reshape(b, 8)
        else:
            alpha_fp16 = torch.full((b, 8), 0.05, dtype=torch.float16, device=dev)
    else:
        if weights_bx256x6 is not None:
            w_act = weights_bx256x6.detach().to(device=dev, dtype=torch.float32).reshape(b, 256, 6)
        elif nf4_taps_bx256_i32 is not None and scales_bx8_fp16 is not None:
            w_act = unpack_mote_taps_nf4_u32(
                nf4_taps_bx256_i32.detach().to(device=dev).reshape(b, 256),
                scales_bx8_fp16.detach().to(device=dev).reshape(b, 8),
            )
        else:
            raise ValueError("Provide ternary_deltas_bx256x6, weights_bx256x6, or (nf4_taps, scales).")
        w_dna = genomic_w_dna_prior(area_i32, arch_u8, device=dev)
        diff_w = (w_act - w_dna).view(b, 8, 32, 6)
        if ternary_tau is not None:
            # Explicit caller threshold (exact |diff| < tau -> 0).
            tau_eff = max(1e-6, float(ternary_tau))
            t_del_w = ternary_deadzone_snap(diff_w, tau_eff)
        else:
            # Warp-scale-relative threshold preserves incremental +1 NF4 bin learning at any warp scale.
            ref_sc = (
                scales_bx8_fp16.detach().to(device=dev, dtype=torch.float32).view(b, 8, 1, 1).clamp_min(FP16_MIN_NORMAL)
                if scales_bx8_fp16 is not None
                else w_act.view(b, 8, 32, 6).abs().amax(dim=(2, 3), keepdim=True).clamp_min(0.10)
            )
            tau_warp = (0.095 * ref_sc).clamp_min(1e-5)
            t_del_w = torch.where(
                diff_w >= tau_warp,
                torch.ones_like(diff_w, dtype=torch.int8),
                torch.where(
                    diff_w <= -tau_warp,
                    -torch.ones_like(diff_w, dtype=torch.int8),
                    torch.zeros_like(diff_w, dtype=torch.int8),
                ),
            )
        act = t_del_w != 0
        cnt = act.sum(dim=(2, 3))
        mean_a = (diff_w.abs() * act.float()).sum(dim=(2, 3)) / cnt.clamp_min(1).float()
        alpha_fp16 = torch.where(
            cnt > 0,
            mean_a.clamp(min=FP16_MIN_NORMAL, max=65_504.0),
            torch.full_like(mean_a, FP16_MIN_NORMAL),
        ).to(torch.float16)
        t_del = t_del_w.reshape(b, 256, 6)

    out[:, 0:320] = pack_base3_6tap_10bit(t_del)
    psi_384, psi_sc_fp16 = pack_spinors_nf3_384b(psi_bx256x4)
    out[:, 320:704] = psi_384

    om_full = torch.nan_to_num(
        omega_bx256.detach().to(device=dev, dtype=torch.float32).reshape(b, 256),
        nan=0.0,
        posinf=65504.0,
        neginf=-65504.0,
    )
    om_warp = om_full.view(b, 8, 32).mean(dim=-1)
    om_min = om_warp.amin(dim=-1).clamp(min=-65504.0, max=65504.0)
    om_span = (om_warp.amax(dim=-1) - om_min).clamp(min=1e-6, max=65504.0)
    om_min_f16 = om_min.to(torch.float16)
    om_span_f16 = om_span.to(torch.float16)
    d_om_warp_u8 = torch.clamp(
        ((om_warp - om_min_f16.float().unsqueeze(-1)) / om_span_f16.float().clamp_min(1e-6).unsqueeze(-1) * 255.0).round(),
        0,
        255,
    ).to(torch.uint8)

    hdr = out[:, 704:768]
    hdr[:, 0:16] = _row_bytes_dev(alpha_fp16, b, torch.float16, 8, 16, dev)
    hdr[:, 16:32] = _row_bytes_dev(psi_sc_fp16, b, torch.float16, 8, 16, dev)
    hdr[:, 32:34] = _row_bytes_dev(w_out_scale_b_fp16, b, torch.float16, 1, 2, dev)
    hdr[:, 34:36] = _row_bytes_dev(om_min_f16, b, torch.float16, 1, 2, dev)
    hdr[:, 36:38] = _row_bytes_dev(om_span_f16, b, torch.float16, 1, 2, dev)
    if moose_f_b_fp16 is not None:
        hdr[:, 38:40] = _row_bytes_dev(moose_f_b_fp16, b, torch.float16, 1, 2, dev)
    else:
        hdr[:, 38:40] = torch.ones((b, 1), dtype=torch.float16, device=dev).view(torch.uint8).reshape(b, 2)
    if moose_u_bx4_bf16 is not None:
        hdr[:, 40:48] = _row_bytes_dev(moose_u_bx4_bf16, b, torch.bfloat16, 4, 8, dev)
    else:
        ident = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.bfloat16, device=dev).unsqueeze(0).expand(b, 4).contiguous()
        hdr[:, 40:48] = ident.view(torch.uint8).reshape(b, 8)
    hdr[:, 48:52] = _row_bytes_dev(generation_b, b, torch.int32, 1, 4, dev)
    hdr[:, 52:60] = d_om_warp_u8
    hdr[:, 60] = _V3_GENOMIC_MAGIC
    hdr[:, 61] = (
        two_o_code_b.detach().to(device=dev, dtype=torch.uint8).reshape(b)
        if two_o_code_b is not None
        else torch.zeros((b,), dtype=torch.uint8, device=dev)
    )
    ahp_u8 = (
        ahp_mask_b.detach().to(device=dev, dtype=torch.uint8).reshape(b)
        if ahp_mask_b is not None
        else torch.zeros((b,), dtype=torch.uint8, device=dev)
    )
    # Full 8-bit ahp_mask: low 6 bits in hdr[63] bits 2..7, high 2 bits in hdr[62] bits 6..7.
    hdr[:, 62] = (area_i32 & 63).to(torch.uint8) | ((ahp_u8 >> 6) << 6)
    hdr[:, 63] = (arch_u8 & 0x03) | ((ahp_u8 & 0x3F) << 2)
    return out


def unpack_mote_batch_from_768b_v3(rows_bx768_u8: Tensor) -> Dict[str, Tensor]:
    """Device-native vectorized unpack of `(B, 768)` `uint8` v3 Genomic-Ternary rows."""
    if rows_bx768_u8.dim() != 2 or int(rows_bx768_u8.shape[1]) != MOTE_V3_QUIESCENT_BYTES:
        raise ValueError(f"Expected (B, {MOTE_V3_QUIESCENT_BYTES}) uint8 tensor, got {tuple(rows_bx768_u8.shape)}.")
    raw = rows_bx768_u8.detach().contiguous()
    dev = raw.device
    b = int(raw.shape[0])
    hdr = raw[:, 704:768].contiguous()
    if b > 0 and not bool((hdr[:, 60] == _V3_GENOMIC_MAGIC).all().item()):
        raise ValueError("Invalid v3 Genomic-Ternary tile magic byte (expected 0xD3).")

    alpha_fp16 = hdr[:, 0:16].clone().view(torch.float16).reshape(b, 8)
    psi_sc_fp16 = hdr[:, 16:32].clone().view(torch.float16).reshape(b, 8)
    wo_fp16 = hdr[:, 32:34].clone().view(torch.float16).reshape(b)
    om_min_fp16 = hdr[:, 34:36].clone().view(torch.float16).reshape(b)
    om_span_fp16 = hdr[:, 36:38].clone().view(torch.float16).reshape(b)
    moose_f_fp16 = hdr[:, 38:40].clone().view(torch.float16).reshape(b)
    moose_u_bf16 = hdr[:, 40:48].clone().view(torch.bfloat16).reshape(b, 4)
    gen_i32 = hdr[:, 48:52].clone().view(torch.int32).reshape(b)
    d_om_warp_u8 = hdr[:, 52:60].clone()
    two_o_u8 = hdr[:, 61].clone()
    area_i32 = (hdr[:, 62] & 63).to(torch.int32)
    flags_u8 = hdr[:, 63]
    arch_u8 = flags_u8 & 0x03
    ahp_u8 = ((flags_u8 >> 2) & 0x3F) | ((hdr[:, 62] >> 6) << 6)

    t_del = unpack_base3_6tap_10bit(raw[:, 0:320])
    psi = unpack_spinors_nf3_384b(raw[:, 320:704], psi_sc_fp16)

    w_dna = genomic_w_dna_prior(area_i32, arch_u8, device=dev)
    w_recon = w_dna + t_del.float() * alpha_fp16.float().view(b, 8, 1, 1).expand(b, 8, 32, 6).reshape(b, 256, 6)
    nf4_taps_i32, nf4_scales_fp16 = (
        pack_mote_taps_nf4_u32(w_recon)
        if b > 0
        else (
            torch.empty((0, 256), dtype=torch.int32, device=dev),
            torch.empty((0, 8), dtype=torch.float16, device=dev),
        )
    )

    om_warp = om_min_fp16.float().unsqueeze(-1) + (d_om_warp_u8.float() / 255.0) * om_span_fp16.float().unsqueeze(-1)
    om_256 = om_warp.unsqueeze(-1).expand(b, 8, 32).reshape(b, 256).contiguous()
    if b > 0:
        d_om_u8 = d_om_warp_u8.to(torch.int32).unsqueeze(-1).expand(b, 8, 32).reshape(b, 256).contiguous()
        nf4_taps_lo = nf4_taps_i32 & 0xFFFFFF
        nf4_domega_u32 = nf4_taps_lo | (d_om_u8 << 24)
    else:
        d_om_u8 = torch.empty((0, 256), dtype=torch.int32, device=dev)
        nf4_taps_lo = torch.empty((0, 256), dtype=torch.int32, device=dev)
        nf4_domega_u32 = torch.empty((0, 256), dtype=torch.int32, device=dev)
    return {
        "psi": psi,
        "weights_256x6": w_recon,
        "ternary_deltas": t_del,
        "alpha_scales_fp16": alpha_fp16,
        "scales_fp16": nf4_scales_fp16,
        "nf4_taps_u32": nf4_taps_lo,
        "d_omega_u8": d_om_u8,
        "nf4_domega_u32": nf4_domega_u32,
        "w_out_scale_fp16": wo_fp16,
        "omega_mean": om_256.mean(dim=-1) if b > 0 else torch.empty((0,), dtype=torch.float32, device=dev),
        "omega_256": om_256,
        "om_min_fp16": om_min_fp16,
        "om_span_fp16": om_span_fp16,
        "area_id": area_i32,
        "archetype": arch_u8,
        "generation": gen_i32,
        "ahp_mask": ahp_u8,
        "moose_u_bf16": moose_u_bf16,
        "moose_f_fp16": moose_f_fp16,
        "two_o_code": two_o_u8,
    }


def pack_hybrid_2mib_extent(rows: Sequence[bytes], *, page_id: int = 0) -> Tuple[bytes, List[int]]:
    """Pack mixed `768 B` (Genomic-Ternary) and `1,536 B` (NF4) rows into one exact `2 MiB` extent.

    Header layout (512 B):
      [0:16]   `<4sIII` (`MTPG`, `fmt_ver=4`, `page_id`, `n_subslots_used`)
      [16:358] `2,730`-bit bitmap (`342 B`): bit `s == 1` marks a `1,536 B` NF4 Mote starting at sub-slot `s`
    Returns `(extent_2mib_bytes, subslot_offsets)`.
    """
    buf = bytearray(EXTENT_ALIGN_BYTES)
    offsets: List[int] = []
    cur = 0
    for row in rows:
        n = len(row)
        if n == MOTE_V3_QUIESCENT_BYTES:
            width = 1
        elif n == MOTE_V2_QUIESCENT_BYTES:
            width = 2
        else:
            raise ValueError(f"Hybrid extent accepts only 768 B or 1,536 B rows, got {n} B.")
        if cur + width > MOTES_PER_COLD_EXTENT_V3:
            raise OverflowError(f"Hybrid extent overflow: need {cur + width} sub-slots > {MOTES_PER_COLD_EXTENT_V3}.")
        pos = COLD_EXTENT_HEADER_BYTES + cur * MOTE_V3_QUIESCENT_BYTES
        buf[pos : pos + n] = row
        if width == 2:
            buf[16 + (cur >> 3)] |= 1 << (cur & 7)
        offsets.append(cur)
        cur += width
    _EXTENT_HDR_STRUCT.pack_into(buf, 0, _EXTENT_MAGIC, 4, int(page_id) & 0xFFFFFFFF, cur)
    return bytes(buf), offsets


def unpack_hybrid_2mib_extent(extent_bytes: bytes) -> Tuple[int, List[Tuple[int, bytes]]]:
    """Unpack a `fmt_ver=4` unified `2 MiB` hybrid extent -> `(page_id, [(subslot, row_bytes), ...])`."""
    if len(extent_bytes) != EXTENT_ALIGN_BYTES:
        raise ValueError(f"Expected {EXTENT_ALIGN_BYTES} B extent, got {len(extent_bytes)} B.")
    magic, fmt_ver, page_id, n_sub = _EXTENT_HDR_STRUCT.unpack_from(extent_bytes, 0)
    if magic != _EXTENT_MAGIC or fmt_ver != 4:
        raise ValueError(f"Expected hybrid extent MTPG v4, got magic={magic!r} fmt_ver={fmt_ver}.")
    if n_sub > MOTES_PER_COLD_EXTENT_V3:
        raise ValueError(f"Corrupt hybrid extent subslot count {n_sub} > {MOTES_PER_COLD_EXTENT_V3}.")
    entries: List[Tuple[int, bytes]] = []
    cur = 0
    while cur < n_sub:
        is_nf4 = ((extent_bytes[16 + (cur >> 3)] >> (cur & 7)) & 1) == 1
        width = 2 if is_nf4 else 1
        if cur + width > n_sub:
            raise ValueError(f"Truncated 2-subslot NF4 entry at subslot {cur}/{n_sub}.")
        pos = COLD_EXTENT_HEADER_BYTES + cur * MOTE_V3_QUIESCENT_BYTES
        entries.append((cur, extent_bytes[pos : pos + width * MOTE_V3_QUIESCENT_BYTES]))
        cur += width
    return int(page_id), entries


class MultiTierSlabPager:
    """Flat-array VRAM <-> DDR <-> NVMe slab pager with zero Python-dict blobs & strict dwell guard."""

    def __init__(
        self,
        pool: SparseMoteColumnPool,
        max_virtual_motes: int,
        warm_ram_capacity_motes: int,
        *,
        cold_store: Optional[CoWMerkleCartridgeStore] = None,
        min_dwell_ticks: int = 10,
        max_nvme_quota_bytes: int = 64 * 1024 ** 3,
        pin_warm_memory: Optional[bool] = None,
        tile_format: Optional[str] = None,
    ) -> None:
        self.pool = pool
        inferred_fmt = getattr(pool, "tile_format", pool.spec.tile_format)
        if tile_format is not None and str(tile_format) != str(inferred_fmt):
            raise ValueError(
                f"MultiTierSlabPager tile_format={tile_format!r} conflicts with pool tile_format={inferred_fmt!r}."
            )
        self.tile_format = str(inferred_fmt)
        if self.tile_format not in VALID_TILE_FORMATS:
            raise ValueError(f"Unknown tile_format {self.tile_format!r}; expected one of {VALID_TILE_FORMATS}.")
        self.is_v2 = self.tile_format in (TILE_FORMAT_V2_POST_FP32, TILE_FORMAT_V2_FULL_NF4_86B)
        self.is_v3_genomic = self.tile_format == TILE_FORMAT_V3_GENOMIC_TERNARY
        self.is_v3_hybrid = self.tile_format == TILE_FORMAT_V3_HYBRID_PFC_NF4
        self.is_post_fp32 = self.is_v2 or self.is_v3_genomic or self.is_v3_hybrid
        if self.is_v3_genomic:
            self.quiescent_bytes = MOTE_V3_QUIESCENT_BYTES
            self.motes_per_cold_extent = MOTES_PER_COLD_EXTENT_V3
            self._warm_subslot_stride = MOTE_V3_QUIESCENT_BYTES
        elif self.is_v3_hybrid:
            self.quiescent_bytes = MOTE_V3_QUIESCENT_BYTES  # sub-slot base unit (PFC/HPC/GNW uses 2)
            self.motes_per_cold_extent = MOTES_PER_COLD_EXTENT_V3
            self._warm_subslot_stride = MOTE_V3_QUIESCENT_BYTES
        elif self.is_v2:
            self.quiescent_bytes = MOTE_V2_QUIESCENT_BYTES
            self.motes_per_cold_extent = MOTES_PER_COLD_EXTENT_V2
            self._warm_subslot_stride = MOTE_V2_QUIESCENT_BYTES
        else:
            self.quiescent_bytes = MOTE_QUIESCENT_BYTES
            self.motes_per_cold_extent = MOTES_PER_COLD_EXTENT
            self._warm_subslot_stride = MOTE_QUIESCENT_BYTES
        self.max_virtual_motes = int(max_virtual_motes)
        self.warm_ram_capacity_motes = int(warm_ram_capacity_motes)
        if self.warm_ram_capacity_motes <= 0 or self.max_virtual_motes <= 0:
            raise ValueError("max_virtual_motes and warm_ram_capacity_motes must be positive.")
        self.cold_store = cold_store
        self.min_dwell_ticks = max(1, int(min_dwell_ticks))
        self.max_nvme_quota_bytes = int(max_nvme_quota_bytes)
        self.simd_isa = detect_host_simd_isa()
        self.awake_mode: bool = True

        self.use_cuda = (self.pool.device.type == "cuda") and torch.cuda.is_available()
        # Cap auto-pinning at 64 MiB so multi-GiB whole-brain warm slabs never hit RLIMIT_MEMLOCK.
        _est_slab_bytes = self.warm_ram_capacity_motes * (
            MOTE_V2_QUIESCENT_BYTES if self.is_v3_hybrid else self.quiescent_bytes
        )
        should_pin = (
            (self.use_cuda and _est_slab_bytes <= 64 * 1024 * 1024)
            if pin_warm_memory is None
            else (bool(pin_warm_memory) and self.use_cuda)
        )
        self.prefetch_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=self.pool.device) if self.use_cuda else None
        )

        # In hybrid mode, each logical Mote slot reserves 2 sub-slots (1,536 B max) for O(1) swap safety
        # while cold 2 MiB extents pack exact variable-width (768 B / 1,536 B) entries with 0 waste.
        self._warm_row_width_u8 = torch.full((self.warm_ram_capacity_motes,), 1, dtype=torch.uint8)
        self.page_table_warm_width_u8 = torch.zeros((self.max_virtual_motes,), dtype=torch.uint8)
        self._warm_storage_bytes_per_slot = (
            MOTE_V2_QUIESCENT_BYTES if self.is_v3_hybrid else self.quiescent_bytes
        )

        # Flat int32 page tables (zero Python dict blobs!)
        self.page_table_vram = torch.full((self.max_virtual_motes,), -1, dtype=torch.int32)
        self.page_table_warm = torch.full((self.max_virtual_motes,), -1, dtype=torch.int32)
        self.page_table_cold = torch.full((self.max_virtual_motes,), -1, dtype=torch.int32)
        self.vram_owner = torch.full((self.pool.n_motes,), -1, dtype=torch.int32)
        self.vram_loaded_tick = torch.full((self.pool.n_motes,), -10_000, dtype=torch.int32)
        self.warm_owner = torch.full((self.warm_ram_capacity_motes,), -1, dtype=torch.int32)
        self.mote_generation = torch.zeros((self.max_virtual_motes,), dtype=torch.int32)
        self.last_touch_tick = torch.zeros((self.max_virtual_motes,), dtype=torch.int32)

        # Contiguous warm RAM slab `(warm_ram_capacity_motes, slot_bytes)` uint8
        self.warm_slab_u8 = torch.zeros(
            (self.warm_ram_capacity_motes, self._warm_storage_bytes_per_slot),
            dtype=torch.uint8,
            pin_memory=should_pin,
        )

        # O(1) free-slot stacks + clock-hand cursor (eliminates O(18M) .nonzero() scans per tick!)
        self._free_vram_stack: List[int] = list(range(self.pool.n_motes - 1, -1, -1))
        self._free_warm_stack: List[int] = list(range(self.warm_ram_capacity_motes - 1, -1, -1))
        self._vram_clock_hand: int = 0

        self.allocated_virtual_motes: int = 0
        self.next_cold_page_id: int = 0
        self.cold_bytes_written: int = 0
        self.awake_nvme_write_count: int = 0
        self.evictions_total: int = 0
        self.prefetches_total: int = 0
        self.dwell_blocks_total: int = 0

    @staticmethod
    def _enc_gid(gid: int) -> int:
        g = int(gid)
        if not (0 <= g < 0xFFFFFFFF):
            raise OverflowError(f"global_mote_id {g} overflows uint32 sentinel range [0, 0xFFFFFFFE].")
        return g if g < 0x80000000 else g - 0x100000000

    @staticmethod
    def _dec_gid(raw_i32: int) -> int:
        v = int(raw_i32)
        return -1 if v == -1 else (v & 0xFFFFFFFF)

    def _pop_free_warm_slot(self, *, allow_cold_backed_evict: bool = False) -> int:
        while self._free_warm_stack:
            s = self._free_warm_stack.pop()
            if int(self.warm_owner[s].item()) == -1:
                return s
        if allow_cold_backed_evict:
            # Only steal a warm slot whose owner ALREADY has a verified cold page (never silent data loss!)
            n_w = int(self.warm_owner.numel())
            best_s = -1
            best_t = 0x7FFFFFFF
            for s in range(n_w):
                ow = self._dec_gid(int(self.warm_owner[s].item()))
                if ow >= 0 and int(self.page_table_cold[ow].item()) != -1:
                    tt = int(self.last_touch_tick[ow].item())
                    if tt < best_t:
                        best_t = tt
                        best_s = s
            if best_s >= 0:
                return best_s
        raise RuntimeError(
            "All warm RAM slots are occupied by non-cold-backed Motes; "
            "flush cold extents during sleep or swap exclusively with an existing warm Mote."
        )

    def _find_free_warm_slot(self) -> int:
        return self._pop_free_warm_slot()

    def _pop_free_vram_slot(self) -> int:
        while self._free_vram_stack:
            s = self._free_vram_stack.pop()
            if int(self.vram_owner[s].item()) == -1:
                return s
        return -1

    def _find_evictable_vram_slot(self, current_tick: int, *, protected_gids: Optional[set[int]] = None) -> int:
        n = int(self.pool.n_motes)
        cur = int(current_tick)
        best_slot = -1
        best_age = -1
        start = self._vram_clock_hand % n
        # Bounded O(min(n, 512)) clock sweep avoids scanning millions of slots per tick
        scan = min(n, 512)
        for step in range(scan):
            idx = (start + step) % n
            if protected_gids and self._dec_gid(int(self.vram_owner[idx].item())) in protected_gids:
                continue
            age = cur - int(self.vram_loaded_tick[idx].item())
            if age >= self.min_dwell_ticks and age > best_age:
                best_age = age
                best_slot = idx
        self._vram_clock_hand = (start + scan) % n
        if best_slot >= 0 or scan == n:
            return best_slot
        ages = (cur - self.vram_loaded_tick).clone()
        if protected_gids:
            for idx in range(n):
                if self._dec_gid(int(self.vram_owner[idx].item())) in protected_gids:
                    ages[idx] = -1
        best_idx = int(torch.argmax(ages).item())
        return best_idx if int(ages[best_idx].item()) >= self.min_dwell_ticks else -1

    def allocate_virtual_motes(self, n_motes: int, *, seed: int = 2026) -> Tuple[int, int]:
        """Allocate virtual Motes directly into contiguous warm RAM slab (O(1) stack, neutral NF4)."""
        count = int(n_motes)
        if count <= 0:
            return self.allocated_virtual_motes, self.allocated_virtual_motes
        start = self.allocated_virtual_motes
        end = start + count
        if end > self.max_virtual_motes:
            raise ValueError(f"Requested {end} virtual Motes exceeds max_virtual_motes={self.max_virtual_motes}.")

        if len(self._free_warm_stack) < count:
            # Rebuild free stack once cleanly if cold flushes happened externally
            self._free_warm_stack = (self.warm_owner == -1).nonzero(as_tuple=False).reshape(-1).flip(0).tolist()
        if len(self._free_warm_stack) < count:
            raise RuntimeError(
                f"Insufficient free warm RAM slots ({len(self._free_warm_stack)} < {count}); "
                "flush cold extents during sleep first."
            )
        chosen_list = [self._pop_free_warm_slot() for _ in range(count)]
        chosen_slots = torch.tensor(chosen_list, dtype=torch.long)

        from mote.column_engine import default_laminar_nf4_taps_u32

        base_taps = default_laminar_nf4_taps_u32(device="cpu")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        chunk = 512
        for off in range(0, count, chunk):
            sz = min(chunk, count - off)
            gids = torch.arange(start + off, start + off + sz, dtype=torch.int64)
            slots = chosen_slots[off : off + sz]
            psi = torch.randn((sz, 256, 4), generator=gen, dtype=torch.float32)
            nrm = psi.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            psi = psi / nrm * math.sqrt(0.5)
            scales = torch.full((sz, 8), 0.25, dtype=torch.float16)
            wo = torch.ones((sz,), dtype=torch.float16)
            om = torch.ones((sz,), dtype=torch.float32)
            om_256 = torch.ones((sz, 256), dtype=torch.float32)
            area = (gids % 64).to(torch.int32)
            arch = torch.zeros((sz,), dtype=torch.uint8)
            gens = torch.zeros((sz,), dtype=torch.int32)
            taps = base_taps.unsqueeze(0).expand(sz, 256).contiguous()
            if self.is_v3_genomic:
                packed = pack_mote_batch_to_768b_v3(
                    psi_bx256x4=psi,
                    area_id_b=area,
                    archetype_b=arch,
                    generation_b=gens,
                    w_out_scale_b_fp16=wo,
                    omega_bx256=om_256,
                    scales_bx8_fp16=scales,
                    nf4_taps_bx256_i32=taps & 0xFFFFFF,
                )
                self.warm_slab_u8[slots] = packed
                self.page_table_warm_width_u8[gids] = 1
            elif self.is_v3_hybrid:
                for i in range(sz):
                    ai = int(area[i].item())
                    ws_i = int(slots[i].item())
                    g_i = int(gids[i].item())
                    if is_hybrid_nf4_area(ai):
                        r_nf4 = pack_mote_batch_to_1536b_v2(
                            psi_bx256x4=psi[i : i + 1],
                            scales_bx8_fp16=scales[i : i + 1],
                            w_out_scale_b_fp16=wo[i : i + 1],
                            omega_bx256=om_256[i : i + 1],
                            area_id_b=area[i : i + 1],
                            archetype_b=arch[i : i + 1],
                            generation_b=gens[i : i + 1],
                            nf4_taps_bx256_i32=taps[i : i + 1] & 0xFFFFFF,
                        )[0]
                        self.warm_slab_u8[ws_i].copy_(r_nf4)
                        self._warm_row_width_u8[ws_i] = 2
                        self.page_table_warm_width_u8[g_i] = 2
                    else:
                        r_g = pack_mote_batch_to_768b_v3(
                            psi_bx256x4=psi[i : i + 1],
                            area_id_b=area[i : i + 1],
                            archetype_b=arch[i : i + 1],
                            generation_b=gens[i : i + 1],
                            w_out_scale_b_fp16=wo[i : i + 1],
                            omega_bx256=om_256[i : i + 1],
                            scales_bx8_fp16=scales[i : i + 1],
                            nf4_taps_bx256_i32=taps[i : i + 1] & 0xFFFFFF,
                        )[0]
                        self.warm_slab_u8[ws_i, :MOTE_V3_QUIESCENT_BYTES].copy_(r_g)
                        self.warm_slab_u8[ws_i, MOTE_V3_QUIESCENT_BYTES:].zero_()
                        self._warm_row_width_u8[ws_i] = 1
                        self.page_table_warm_width_u8[g_i] = 1
            elif self.is_v2:
                packed = pack_mote_batch_to_1536b_v2(
                    psi_bx256x4=psi,
                    scales_bx8_fp16=scales,
                    w_out_scale_b_fp16=wo,
                    omega_bx256=om_256,
                    area_id_b=area,
                    archetype_b=arch,
                    generation_b=gens,
                    nf4_taps_bx256_i32=taps,
                )
                self.warm_slab_u8[slots] = packed
            else:
                packed = pack_mote_batch_to_2560b(
                    psi_bx256x4=psi,
                    scales_bx8_fp16=scales,
                    w_out_scale_b_fp16=wo,
                    omega_mean_b=om,
                    omega_bx256=om_256,
                    area_id_b=area,
                    archetype_b=arch,
                    generation_b=gens,
                    nf4_taps_bx256_i32=taps,
                )
                self.warm_slab_u8[slots] = packed
            self.page_table_warm[gids] = slots.to(torch.int32)
            gids_i32 = torch.where(gids < 0x80000000, gids, gids - 0x100000000).to(torch.int32)
            self.warm_owner[slots] = gids_i32

        self.allocated_virtual_motes = end
        return start, end

    def bind_existing_resident_columns(self, resident_ids: Sequence[int], current_tick: int = 0) -> None:
        """Reserve already-populated pool slots so prefetch never clobbers neonatal Motes."""
        reserved: set[int] = set()
        for raw_cid in resident_ids:
            cid = int(raw_cid)
            if 0 <= cid < self.pool.n_motes and cid < self.max_virtual_motes:
                self.page_table_vram[cid] = cid
                self.vram_owner[cid] = cid
                self.vram_loaded_tick[cid] = int(current_tick)
                self.last_touch_tick[cid] = int(current_tick)
                reserved.add(cid)
        if reserved:
            self._free_vram_stack = [s for s in self._free_vram_stack if s not in reserved]
            self.allocated_virtual_motes = max(self.allocated_virtual_motes, max(reserved) + 1)

    def reserve_budded_child_slot(
        self,
        current_tick: int,
        *,
        overlay: Optional[AwakePlasticityOverlay] = None,
        router: Optional[object] = None,
        protected_gids: Optional[set[int]] = None,
    ) -> Optional[Tuple[int, int]]:
        """Atomically reserve `(child_gid, child_phys_slot)` in VRAM for mitotic budding."""
        if self.allocated_virtual_motes >= self.max_virtual_motes:
            return None
        child_vs = self._pop_free_vram_slot()
        if child_vs < 0:
            victim_vs = self._find_evictable_vram_slot(current_tick, protected_gids=protected_gids)
            if victim_vs < 0:
                prot = protected_gids or set()
                n = self.pool.n_motes
                best_age = -1
                for idx in range(n):
                    owner_gid = self._dec_gid(int(self.vram_owner[idx].item()))
                    if owner_gid >= 0 and owner_gid not in prot:
                        age = int(current_tick) - int(self.vram_loaded_tick[idx].item())
                        if age > best_age:
                            best_age = age
                            victim_vs = idx
            if victim_vs < 0:
                return None
            try:
                ok = self.evict_vram_slot_to_warm(
                    victim_vs, current_tick, overlay=overlay, router=router, force=True
                )
            except RuntimeError:
                return None
            if not ok:
                return None
            child_vs = self._pop_free_vram_slot()
            if child_vs < 0:
                return None

        child_gid = self.allocated_virtual_motes
        self.allocated_virtual_motes += 1
        self.page_table_vram[child_gid] = child_vs
        self.vram_owner[child_vs] = self._enc_gid(child_gid)
        self.page_table_warm[child_gid] = -1
        self.page_table_cold[child_gid] = -1
        self.page_table_warm_width_u8[child_gid] = 0
        self.vram_loaded_tick[child_vs] = int(current_tick)
        self.last_touch_tick[child_gid] = int(current_tick)
        return child_gid, child_vs

    def evict_vram_slot_to_warm(
        self,
        vram_slot: int,
        current_tick: int,
        *,
        overlay: Optional[AwakePlasticityOverlay] = None,
        router: Optional[object] = None,
        force: bool = False,
    ) -> bool:
        """Evict a hot VRAM slot to warm RAM slab, strictly enforcing `tau_dwell >= min_dwell_ticks`."""
        vs = int(vram_slot)
        if not (0 <= vs < self.pool.n_motes):
            raise IndexError(f"vram_slot {vs} out of range [0, {self.pool.n_motes}).")
        gid = self._dec_gid(int(self.vram_owner[vs].item()))
        if gid < 0:
            return True
        dwell = int(current_tick) - int(self.vram_loaded_tick[vs].item())
        if not force and dwell < self.min_dwell_ticks:
            self.dwell_blocks_total += 1
            return False

        # Pre-reserve destination warm slot BEFORE consolidating overlay or releasing awake slot!
        ws = int(self.page_table_warm[gid].item())
        popped_new_ws = False
        if ws < 0:
            ws = self._pop_free_warm_slot(allow_cold_backed_evict=True)
            popped_new_ws = True

        row_width = 1
        try:
            # Stage packed row using base + pending delta without destroying hot overlay on failure.
            if self.is_post_fp32:
                om_v2 = self.pool.decode_v2_omega(vs).unsqueeze(0)
                moose_u = self.pool.scales_meta_fp16[vs : vs + 1, 12:16].view(torch.bfloat16).reshape(1, 4)
                moose_f = self.pool.scales_meta_fp16[vs : vs + 1, 16]
                two_o = self.pool.scales_meta_fp16[vs, 17:18].view(torch.uint8)[0:1].clone()
                area_id_val = int(self.pool.col_area_ids[vs].item())
                use_v3_row = self.is_v3_genomic or (self.is_v3_hybrid and not is_hybrid_nf4_area(area_id_val))
                if overlay is not None:
                    awake_slot = int(self.pool.col_awake_slots[vs].item())
                    if 0 <= awake_slot < overlay.max_awake:
                        overlay.consolidate_slot_to_nf4(
                            vs,
                            awake_slot,
                            self.pool.nf4_taps_u32,
                            self.pool.scales_fp16,
                            preserve_high_byte=True,
                        )
                self.pool.release_awake_slot(vs, overlay=overlay)
                if use_v3_row:
                    row = pack_mote_batch_to_768b_v3(
                        psi_bx256x4=self.pool.psi_pool_bf16[vs : vs + 1].float(),
                        area_id_b=self.pool.col_area_ids[vs : vs + 1],
                        archetype_b=self.pool.col_archetypes[vs : vs + 1],
                        generation_b=self.mote_generation[gid : gid + 1],
                        w_out_scale_b_fp16=self.pool.scales_meta_fp16[vs : vs + 1, 8],
                        omega_bx256=om_v2,
                        scales_bx8_fp16=self.pool.scales_meta_fp16[vs : vs + 1, :8],
                        nf4_taps_bx256_i32=self.pool.nf4_domega_u32[vs : vs + 1] & 0xFFFFFF,
                        ahp_mask_b=self.pool.col_ahp_mask[vs : vs + 1],
                        moose_u_bx4_bf16=moose_u,
                        moose_f_b_fp16=moose_f,
                        two_o_code_b=two_o,
                    )[0]
                    row_width = 1
                    if self.is_v3_hybrid:
                        om_std = float(om_v2.view(8, 32).std(dim=-1).max().item())
                        w_orig = unpack_mote_taps_nf4_u32(
                            (self.pool.nf4_domega_u32[vs : vs + 1] & 0xFFFFFF),
                            self.pool.scales_meta_fp16[vs : vs + 1, :8],
                        )
                        unp_chk = unpack_mote_batch_from_768b_v3(row.unsqueeze(0))
                        w_rec = unp_chk["weights_256x6"]
                        rel_dist = float((w_orig - w_rec).norm().item() / max(1e-6, float(w_orig.norm().item())))
                        if om_std > 0.05 or rel_dist > 0.35:
                            use_v3_row = False
                if not use_v3_row:
                    row = pack_mote_batch_to_1536b_v2(
                        psi_bx256x4=self.pool.psi_pool_bf16[vs : vs + 1].float(),
                        scales_bx8_fp16=self.pool.scales_meta_fp16[vs : vs + 1, :8],
                        w_out_scale_b_fp16=self.pool.scales_meta_fp16[vs : vs + 1, 8],
                        omega_bx256=om_v2,
                        area_id_b=self.pool.col_area_ids[vs : vs + 1],
                        archetype_b=self.pool.col_archetypes[vs : vs + 1],
                        generation_b=self.mote_generation[gid : gid + 1],
                        ahp_mask_b=self.pool.col_ahp_mask[vs : vs + 1],
                        nf4_taps_bx256_i32=self.pool.nf4_domega_u32[vs : vs + 1] & 0xFFFFFF,
                        moose_u_bx4_bf16=moose_u,
                        moose_f_b_fp16=moose_f,
                        two_o_code_b=two_o,
                    )[0]
                    row_width = 2
            else:
                if overlay is not None:
                    awake_slot = int(self.pool.col_awake_slots[vs].item())
                    if 0 <= awake_slot < overlay.max_awake:
                        overlay.consolidate_slot_to_nf4(
                            vs,
                            awake_slot,
                            self.pool.nf4_taps_u32,
                            self.pool.scales_fp16,
                            preserve_high_byte=False,
                        )
                self.pool.release_awake_slot(vs, overlay=overlay)
                row = pack_mote_batch_to_2560b(
                    psi_bx256x4=self.pool.psi_pool[vs : vs + 1],
                    scales_bx8_fp16=self.pool.scales_fp16[vs : vs + 1],
                    w_out_scale_b_fp16=self.pool.w_out_scale_fp16[vs : vs + 1],
                    omega_mean_b=self.pool.omega_pool[vs : vs + 1].mean(dim=-1),
                    omega_bx256=self.pool.omega_pool[vs : vs + 1],
                    area_id_b=self.pool.col_area_ids[vs : vs + 1],
                    archetype_b=self.pool.col_archetypes[vs : vs + 1],
                    generation_b=self.mote_generation[gid : gid + 1],
                    ahp_mask_b=self.pool.col_ahp_mask[vs : vs + 1],
                    nf4_taps_bx256_i32=self.pool.nf4_taps_u32[vs : vs + 1],
                )[0]
        except Exception:
            if popped_new_ws:
                self._free_warm_stack.append(ws)
            raise

        prev_owner = self._dec_gid(int(self.warm_owner[ws].item()))
        if prev_owner >= 0 and prev_owner != gid:
            self.page_table_warm[prev_owner] = -1
        if self.is_v3_hybrid and row_width == 1:
            self.warm_slab_u8[ws, :MOTE_V3_QUIESCENT_BYTES].copy_(row)
            self.warm_slab_u8[ws, MOTE_V3_QUIESCENT_BYTES:].zero_()
            self._warm_row_width_u8[ws] = 1
            self.page_table_warm_width_u8[gid] = 1
        elif self.is_v3_hybrid:
            self.warm_slab_u8[ws].copy_(row)
            self._warm_row_width_u8[ws] = 2
            self.page_table_warm_width_u8[gid] = 2
        else:
            self.warm_slab_u8[ws].copy_(row)
        self.warm_owner[ws] = self._enc_gid(gid)
        self.page_table_warm[gid] = ws
        self.page_table_vram[gid] = -1
        self.vram_owner[vs] = -1
        self.vram_loaded_tick[vs] = -10_000
        self.pool.col_ahp_mask[vs] = 0
        self._free_vram_stack.append(vs)
        self.last_touch_tick[gid] = int(current_tick)
        if router is not None and hasattr(router, "set_residency"):
            router.set_residency(gid, False)  # type: ignore[attr-defined]
        growth_obj = getattr(self, "growth", None)
        if growth_obj is not None:
            rec = growth_obj.records.get(gid)
            if rec is not None and rec.is_awake:
                rec.is_awake = False
                growth_obj._awake_count = max(0, growth_obj._awake_count - 1)
        self.evictions_total += 1
        return True

    def _read_cold_mote_row(self, global_mote_id: int) -> Tensor:
        if self.cold_store is None:
            raise RuntimeError(f"Mote {global_mote_id} is cold-paged but no cold_store is attached.")
        packed_ref = int(self.page_table_cold[global_mote_id].item())
        if packed_ref == -1:
            raise KeyError(f"Mote {global_mote_id} has no cold page entry.")
        # Signed int32 two's-complement linear addressing (sentinel=-1):
        #   v1 (819/extent):   > 549B neurons (full 32-bit > 1,099B)
        #   v2 (1,365/extent): > 900B neurons (full 32-bit = 1,099.5B)
        page_id, row_idx = decode_cold_extent_ref(packed_ref, slots_per_extent=self.motes_per_cold_extent)
        raw = self.cold_store.read_live_page(page_id)
        magic, fmt_ver, hdr_pid, count = _EXTENT_HDR_STRUCT.unpack_from(raw, 0)
        if self.is_v3_hybrid:
            expected_ver = 4
        elif self.is_v3_genomic:
            expected_ver = 3
        elif self.is_v2:
            expected_ver = 2
        else:
            expected_ver = 1
        if magic != _EXTENT_MAGIC or fmt_ver != expected_ver:
            raise ValueError(
                f"Cold extent header mismatch on page {page_id}: magic={magic!r}, fmt_ver={fmt_ver}, expected_ver={expected_ver}."
            )
        if hdr_pid != page_id or count > self.motes_per_cold_extent or not (0 <= row_idx < count):
            raise IndexError(
                f"Cold extent slot out of bounds on page {page_id} (hdr_pid={hdr_pid}, row_idx={row_idx}, count={count}, max={self.motes_per_cold_extent})."
            )
        if self.is_v3_hybrid:
            is_nf4 = ((raw[16 + (row_idx >> 3)] >> (row_idx & 7)) & 1) == 1
            width = 2 if is_nf4 else 1
            if row_idx + width > count:
                raise ValueError(f"Truncated hybrid NF4 cold entry at subslot {row_idx}/{count}.")
            nbytes = width * MOTE_V3_QUIESCENT_BYTES
            off = COLD_EXTENT_HEADER_BYTES + row_idx * MOTE_V3_QUIESCENT_BYTES
            return torch.frombuffer(bytearray(raw[off : off + nbytes]), dtype=torch.uint8).clone()
        off = COLD_EXTENT_HEADER_BYTES + row_idx * self.quiescent_bytes
        return torch.frombuffer(bytearray(raw[off : off + self.quiescent_bytes]), dtype=torch.uint8).clone()

    def prefetch_to_vram(
        self,
        global_mote_ids: Sequence[int] | Tensor,
        current_tick: int,
        *,
        overlay: Optional[AwakePlasticityOverlay] = None,
        router: Optional[object] = None,
        protected_ids: Optional[Sequence[int] | Tensor] = None,
    ) -> Tuple[List[int], List[int]]:
        """Page requested global Motes into hot VRAM slots (O(1) stack + 256x12-bit omega restore)."""
        if isinstance(global_mote_ids, Tensor):
            gids = [int(x) for x in global_mote_ids.detach().cpu().reshape(-1).tolist()]
        else:
            gids = [int(x) for x in global_mote_ids]
        prot_set: set[int] = set(gids)
        if protected_ids is not None:
            if isinstance(protected_ids, Tensor):
                prot_set.update(int(x) for x in protected_ids.detach().cpu().reshape(-1).tolist())
            else:
                prot_set.update(int(x) for x in protected_ids)

        slots_out: List[int] = []
        deferred: List[int] = []
        # Phase 1: Pure read-only validation & staging of ALL incoming rows (ZERO state mutation!).
        pending_entries: List[Tuple[int, int, Optional[Tensor]]] = []  # (gid, from_warm_slot_or_-2_resident, row)
        seen_miss: set[int] = set()
        for gid in gids:
            if not (0 <= gid < self.max_virtual_motes):
                raise IndexError(f"global_mote_id {gid} out of range [0, {self.max_virtual_motes}).")
            cur_vs = int(self.page_table_vram[gid].item())
            if cur_vs >= 0:
                pending_entries.append((gid, -2, None))
                continue
            if gid in seen_miss:
                continue
            seen_miss.add(gid)
            ws = int(self.page_table_warm[gid].item())
            if ws >= 0:
                if self.is_v3_hybrid and int(self._warm_row_width_u8[ws].item()) == 1:
                    row = self.warm_slab_u8[ws : ws + 1, :MOTE_V3_QUIESCENT_BYTES].clone()
                else:
                    row = self.warm_slab_u8[ws : ws + 1].clone()
                pending_entries.append((gid, ws, row))
            else:
                row = self._read_cold_mote_row(gid).unsqueeze(0)
                pending_entries.append((gid, -1, row))

        # Phase 2: Reserve VRAM slots (evicting victims transactionally where needed).
        staged_by_width: Dict[int, List[Tuple[int, int, Tensor, int]]] = {}
        committed_gids_in_burst: Dict[int, int] = {}
        for gid, from_warm_slot, row in pending_entries:
            if from_warm_slot == -2:
                cur_vs = int(self.page_table_vram[gid].item())
                self.last_touch_tick[gid] = int(current_tick)
                slots_out.append(cur_vs)
                continue
            if gid in committed_gids_in_burst:
                slots_out.append(committed_gids_in_burst[gid])
                continue
            assert row is not None
            target_vs = self._pop_free_vram_slot()
            if target_vs >= 0:
                if from_warm_slot >= 0 and self._dec_gid(int(self.warm_owner[from_warm_slot].item())) == gid:
                    self.warm_owner[from_warm_slot] = -1
                    self.page_table_warm[gid] = -1
                    self.page_table_warm_width_u8[gid] = 0
                    self._free_warm_stack.append(from_warm_slot)
                    from_warm_slot = -1
            else:
                target_vs = self._find_evictable_vram_slot(current_tick, protected_gids=prot_set)
                if target_vs < 0:
                    self.dwell_blocks_total += 1
                    deferred.append(gid)
                    continue
                lent_ws = False
                prev_w = 0
                if from_warm_slot >= 0 and self._dec_gid(int(self.warm_owner[from_warm_slot].item())) == gid:
                    prev_w = int(self.page_table_warm_width_u8[gid].item())
                    self.warm_owner[from_warm_slot] = -1
                    self.page_table_warm[gid] = -1
                    self.page_table_warm_width_u8[gid] = 0
                    self._free_warm_stack.append(from_warm_slot)
                    lent_ws = True

                def _restore_lent_warm() -> None:
                    if lent_ws:
                        if from_warm_slot in self._free_warm_stack:
                            self._free_warm_stack.remove(from_warm_slot)
                        self.warm_owner[from_warm_slot] = self._enc_gid(gid)
                        self.page_table_warm[gid] = from_warm_slot
                        self.page_table_warm_width_u8[gid] = prev_w

                try:
                    evicted = self.evict_vram_slot_to_warm(target_vs, current_tick, overlay=overlay, router=router)
                except RuntimeError as exc:
                    _restore_lent_warm()
                    if "non-cold-backed" in str(exc) or "warm RAM" in str(exc):
                        deferred.append(gid)
                        continue
                    raise
                except Exception:
                    _restore_lent_warm()
                    raise
                if not evicted:
                    _restore_lent_warm()
                    deferred.append(gid)
                    continue
                if lent_ws and self._dec_gid(int(self.warm_owner[from_warm_slot].item())) != gid:
                    from_warm_slot = -1
                if self._free_vram_stack and self._free_vram_stack[-1] == target_vs:
                    self._free_vram_stack.pop()
            # Reserve target_vs in-flight so subsequent burst items never evict it.
            self.vram_owner[target_vs] = self._enc_gid(gid)
            self.vram_loaded_tick[target_vs] = int(current_tick)
            prot_set.add(gid)
            committed_gids_in_burst[gid] = target_vs
            staged_by_width.setdefault(int(row.shape[1]), []).append((gid, target_vs, row, from_warm_slot))
            slots_out.append(target_vs)

        # Phase 3: Unpack & scatter tensors into device pool FIRST; commit residency tables ONLY AFTER scatter!
        dev = self.pool.device
        for row_len, items in staged_by_width.items():
            batch_rows_cpu = torch.cat([it[2] for it in items], dim=0)
            gids_batch = [it[0] for it in items]
            vs_list = [it[1] for it in items]
            ws_list = [it[3] for it in items]
            vs_t = torch.tensor(vs_list, dtype=torch.long, device=dev)

            def _apply_unpacked(unpacked_d: Dict[str, Tensor], *, non_blocking: bool) -> None:
                if self.is_post_fp32:
                    self.pool.psi_pool_bf16[vs_t] = unpacked_d["psi"].to(dev, dtype=torch.bfloat16, non_blocking=non_blocking)
                    self.pool.scales_meta_fp16[vs_t, :8] = unpacked_d["scales_fp16"].to(dev, non_blocking=non_blocking)
                    self.pool.scales_meta_fp16[vs_t, 8] = unpacked_d["w_out_scale_fp16"].to(dev, non_blocking=non_blocking)
                    self.pool.scales_meta_fp16[vs_t, 9] = unpacked_d["om_min_fp16"].to(dev, non_blocking=non_blocking)
                    self.pool.scales_meta_fp16[vs_t, 10] = unpacked_d["om_span_fp16"].to(dev, non_blocking=non_blocking)
                    moose_u_dev = unpacked_d["moose_u_bf16"].to(dev, non_blocking=non_blocking)
                    self.pool.scales_meta_fp16[vs_t, 12:16] = moose_u_dev.view(torch.float16)
                    self.pool.scales_meta_fp16[vs_t, 16] = unpacked_d["moose_f_fp16"].to(dev, non_blocking=non_blocking)
                    two_o_dev = unpacked_d["two_o_code"].to(dev, non_blocking=non_blocking)
                    self.pool.scales_meta_fp16[vs_t, 17:18] = torch.stack(
                        [two_o_dev, torch.zeros_like(two_o_dev)], dim=-1
                    ).contiguous().view(torch.float16)
                    if "nf4_domega_u32" in unpacked_d:
                        self.pool.nf4_domega_u32[vs_t] = unpacked_d["nf4_domega_u32"].to(dev, non_blocking=non_blocking)
                    else:
                        self.pool.nf4_domega_u32[vs_t] = unpacked_d["nf4_taps_u32"].to(dev, non_blocking=non_blocking)
                        for idx_b, vs_i in enumerate(vs_list):
                            self.pool.encode_v2_omega(vs_i, unpacked_d["omega_256"][idx_b])
                    self.pool.col_area_ids[vs_t] = unpacked_d["area_id"].to(dev, non_blocking=non_blocking)
                    self.pool.col_archetypes[vs_t] = unpacked_d["archetype"].to(dev, non_blocking=non_blocking)
                    self.pool.col_ahp_mask[vs_t] = unpacked_d["ahp_mask"].to(dev, non_blocking=non_blocking)
                else:
                    self.pool.psi_pool[vs_t] = unpacked_d["psi"].to(dev, non_blocking=non_blocking)
                    self.pool.scales_fp16[vs_t] = unpacked_d["scales_fp16"].to(dev, non_blocking=non_blocking)
                    self.pool.w_out_scale_fp16[vs_t] = unpacked_d["w_out_scale_fp16"].to(dev, non_blocking=non_blocking)
                    self.pool.omega_pool[vs_t] = unpacked_d["omega_256"].to(dev, non_blocking=non_blocking)
                    self.pool.col_area_ids[vs_t] = unpacked_d["area_id"].to(dev, non_blocking=non_blocking)
                    self.pool.col_archetypes[vs_t] = unpacked_d["archetype"].to(dev, non_blocking=non_blocking)
                    self.pool.col_ahp_mask[vs_t] = unpacked_d["ahp_mask"].to(dev, non_blocking=non_blocking)
                    self.pool.nf4_taps_u32[vs_t] = unpacked_d["nf4_taps_u32"].to(dev, non_blocking=non_blocking)

            if self.prefetch_stream is not None and row_len in (MOTE_V3_QUIESCENT_BYTES, MOTE_V2_QUIESCENT_BYTES):
                with torch.cuda.stream(self.prefetch_stream):
                    rows_dev = batch_rows_cpu.to(dev, non_blocking=True)
                    unpacked = (
                        unpack_mote_batch_from_768b_v3(rows_dev)
                        if row_len == MOTE_V3_QUIESCENT_BYTES
                        else unpack_mote_batch_from_1536b_v2(rows_dev)
                    )
                    _apply_unpacked(unpacked, non_blocking=True)
            else:
                if row_len == MOTE_V3_QUIESCENT_BYTES:
                    unpacked = unpack_mote_batch_from_768b_v3(batch_rows_cpu)
                elif row_len == MOTE_V2_QUIESCENT_BYTES:
                    unpacked = unpack_mote_batch_from_1536b_v2(batch_rows_cpu)
                else:
                    unpacked = unpack_mote_batch_from_2560b(batch_rows_cpu)
                if self.prefetch_stream is not None:
                    with torch.cuda.stream(self.prefetch_stream):
                        _apply_unpacked(unpacked, non_blocking=True)
                else:
                    _apply_unpacked(unpacked, non_blocking=False)

            if self.prefetch_stream is not None:
                torch.cuda.current_stream(self.pool.device).wait_stream(self.prefetch_stream)

            gens_cpu = unpacked["generation"].detach().cpu()
            growth_obj = getattr(self, "growth", None)
            for idx_b, (gid_i, target_vs, from_ws) in enumerate(zip(gids_batch, vs_list, ws_list)):
                if from_ws >= 0 and self._dec_gid(int(self.warm_owner[from_ws].item())) == gid_i:
                    self.warm_owner[from_ws] = -1
                    self.page_table_warm[gid_i] = -1
                    self.page_table_warm_width_u8[gid_i] = 0
                    self._free_warm_stack.append(from_ws)
                elif from_ws >= 0 and int(self.page_table_warm[gid_i].item()) == -1:
                    self.page_table_warm_width_u8[gid_i] = 0
                self.pool.release_awake_slot(target_vs, overlay=overlay)
                self.pool.acquire_awake_slot(target_vs, overlay=overlay)
                self.page_table_cold[gid_i] = -1
                self.page_table_vram[gid_i] = target_vs
                self.vram_owner[target_vs] = self._enc_gid(gid_i)
                self.vram_loaded_tick[target_vs] = int(current_tick)
                self.last_touch_tick[gid_i] = int(current_tick)
                self.mote_generation[gid_i] = gens_cpu[idx_b]
                if router is not None and hasattr(router, "set_residency"):
                    router.set_residency(gid_i, True)  # type: ignore[attr-defined]
                if growth_obj is not None:
                    rec = growth_obj.records.get(gid_i)
                    if rec is not None and not rec.is_awake:
                        rec.is_awake = True
                        rec.last_routed_tick = int(current_tick)
                        growth_obj._awake_count += 1
                self.prefetches_total += 1

        return slots_out, deferred

    def flush_warm_range_to_cold_sleep(self, warm_slots: Sequence[int]) -> List[int]:
        """Pack warm RAM rows into 2 MiB CoW Merkle cold extents strictly during sleep."""
        if self.awake_mode:
            self.awake_nvme_write_count += 1
            raise RuntimeError("Cannot flush cold NVMe extents while awake_mode=True (zero awake NVMe writes).")
        if self.cold_store is None:
            raise RuntimeError("No CoWMerkleCartridgeStore attached for cold flushing.")

        # Deduplicate warm_slots so duplicate indices never trigger page_table_cold[-1] overwrite.
        valid_slots = [
            s for s in dict.fromkeys(int(x) for x in warm_slots)
            if int(self.warm_owner[s].item()) != -1
        ]
        if not valid_slots:
            return []

        if self.is_v3_hybrid:
            # Variable-width 2 MiB extents (fmt_ver=4, 2,730 sub-slots max)
            batches: List[List[int]] = []
            cur_b: List[int] = []
            cur_w = 0
            for ws in valid_slots:
                w = int(self._warm_row_width_u8[ws].item())
                if w not in (1, 2):
                    w = 2
                if cur_b and cur_w + w > MOTES_PER_COLD_EXTENT_V3:
                    batches.append(cur_b)
                    cur_b = []
                    cur_w = 0
                cur_b.append(ws)
                cur_w += w
            if cur_b:
                batches.append(cur_b)
            n_extents = len(batches)
            projected = self.cold_bytes_written + n_extents * EXTENT_ALIGN_BYTES
            if projected > self.max_nvme_quota_bytes:
                raise OSError(
                    f"Cold NVMe quota exceeded: {projected} B > {self.max_nvme_quota_bytes} B."
                )
            written_pages: List[int] = []
            pending_updates: List[Tuple[int, int, int, int]] = []
            orig_next_cold_page_id = self.next_cold_page_id
            prev_awake = self.cold_store.awake_mode
            self.cold_store.awake_mode = False
            try:
                self.cold_store.begin_shadow_epoch()
                for b_idx, batch_slots in enumerate(batches):
                    page_id = orig_next_cold_page_id + b_idx
                    row_blobs: List[bytes] = []
                    gids_b: List[int] = []
                    for ws in batch_slots:
                        w = int(self._warm_row_width_u8[ws].item())
                        if w == 1:
                            row_blobs.append(self.warm_slab_u8[ws, :MOTE_V3_QUIESCENT_BYTES].numpy().tobytes())
                        else:
                            row_blobs.append(self.warm_slab_u8[ws].numpy().tobytes())
                        gids_b.append(self._dec_gid(int(self.warm_owner[ws].item())))
                    ext_bytes, sub_offsets = pack_hybrid_2mib_extent(row_blobs, page_id=page_id)
                    for ws, gid, sub_off in zip(batch_slots, gids_b, sub_offsets):
                        pending_updates.append((ws, gid, page_id, sub_off))
                    self.cold_store.stage_dirty_extent(page_id, ext_bytes)
                    written_pages.append(page_id)
                committed, _, _ = self.cold_store.commit_shadow_epoch(external_gate_passed=True)
                if not committed:
                    raise OSError("Hybrid cold shadow epoch failed to commit.")
            finally:
                self.cold_store.awake_mode = prev_awake
            # Only mutate page tables, page counter & free warm slots AFTER commit succeeds!
            self.next_cold_page_id = orig_next_cold_page_id + len(batches)
            for ws, gid, page_id, sub_off in pending_updates:
                self.page_table_cold[gid] = encode_cold_extent_ref(
                    page_id, sub_off, slots_per_extent=MOTES_PER_COLD_EXTENT_V3
                )
                self.page_table_warm[gid] = -1
                self.page_table_warm_width_u8[gid] = 0
                self.warm_owner[ws] = -1
                self._free_warm_stack.append(ws)
            self.cold_bytes_written += n_extents * EXTENT_ALIGN_BYTES
            return written_pages

        n_extents = (len(valid_slots) + self.motes_per_cold_extent - 1) // self.motes_per_cold_extent
        projected = self.cold_bytes_written + n_extents * EXTENT_ALIGN_BYTES
        if projected > self.max_nvme_quota_bytes:
            raise OSError(
                f"Cold NVMe quota exceeded: {projected} B > {self.max_nvme_quota_bytes} B."
            )

        written_pages = []
        pending_std: List[Tuple[int, int, int, int]] = []
        orig_next_cold_page_id = self.next_cold_page_id
        prev_awake = self.cold_store.awake_mode
        self.cold_store.awake_mode = False
        try:
            self.cold_store.begin_shadow_epoch()
            fmt_ver = 3 if self.is_v3_genomic else (2 if self.is_v2 else 1)
            for e_idx, off in enumerate(range(0, len(valid_slots), self.motes_per_cold_extent)):
                batch_slots = valid_slots[off : off + self.motes_per_cold_extent]
                page_id = orig_next_cold_page_id + e_idx
                buf = bytearray(EXTENT_ALIGN_BYTES)
                _EXTENT_HDR_STRUCT.pack_into(buf, 0, _EXTENT_MAGIC, fmt_ver, page_id, len(batch_slots))
                for r_idx, ws in enumerate(batch_slots):
                    pos = COLD_EXTENT_HEADER_BYTES + r_idx * self.quiescent_bytes
                    buf[pos : pos + self.quiescent_bytes] = self.warm_slab_u8[ws].numpy().tobytes()
                    gid = self._dec_gid(int(self.warm_owner[ws].item()))
                    pending_std.append((ws, gid, page_id, r_idx))
                self.cold_store.stage_dirty_extent(page_id, bytes(buf))
                written_pages.append(page_id)

            committed, _, _ = self.cold_store.commit_shadow_epoch(external_gate_passed=True)
            if not committed:
                raise OSError("Cold shadow epoch failed to commit.")
        finally:
            self.cold_store.awake_mode = prev_awake
        # Only mutate page tables, page counter & free warm slots AFTER commit succeeds!
        self.next_cold_page_id = orig_next_cold_page_id + n_extents
        for ws, gid, page_id, r_idx in pending_std:
            self.page_table_cold[gid] = encode_cold_extent_ref(
                page_id, r_idx, slots_per_extent=self.motes_per_cold_extent
            )
            self.page_table_warm[gid] = -1
            self.page_table_warm_width_u8[gid] = 0
            self.warm_owner[ws] = -1
            self._free_warm_stack.append(ws)
        self.cold_bytes_written += n_extents * EXTENT_ALIGN_BYTES
        return written_pages

    def residency_summary(self) -> Dict[str, int | str]:
        return {
            "simd_isa": self.simd_isa,
            "tile_format": self.tile_format,
            "quiescent_bytes": int(self.quiescent_bytes),
            "warm_slot_bytes": int(self._warm_storage_bytes_per_slot),
            "warm_slab_bytes": int(self.warm_slab_u8.numel()),
            "motes_per_cold_extent": int(self.motes_per_cold_extent),
            "allocated_virtual_motes": int(self.allocated_virtual_motes),
            "vram_resident": int((self.vram_owner != -1).sum().item()),
            "warm_resident": int((self.warm_owner != -1).sum().item()),
            "cold_resident": int((self.page_table_cold != -1).sum().item()),
            "cold_bytes_written": int(self.cold_bytes_written),
            "awake_nvme_write_count": int(self.awake_nvme_write_count),
            "dwell_blocks_total": int(self.dwell_blocks_total),
        }

    def verify_warm_slab_streaming_fold(
        self,
        warm_slots: Sequence[int],
        rhs_weights: Optional[Tensor] = None,
        *,
        slice_width: int = 36,
        expected: Optional[Tensor] = None,
        tol: float = 1e-4,
    ) -> Dict[str, object]:
        """Verify warm slab bytes via `Wit-Product` `<=36`-slice suffix-checkpoint streaming fold.

        Holds at most 1 slice (`<= 36` Motes) + 1 running accumulator live at any instant.
        """
        slots = [int(s) for s in warm_slots]
        cap = int(self.warm_slab_u8.shape[0])
        for s in slots:
            if not (0 <= s < cap):
                raise IndexError(f"warm_slot {s} out of range [0, {cap}).")
        n_slots = len(slots)
        if n_slots == 0:
            rhs = torch.empty((0,), dtype=torch.float64)
            return wit_product_streaming_verify_fold(
                lambda _s, _e: torch.empty((self._warm_storage_bytes_per_slot, 0), dtype=torch.float64),
                rhs,
                n_cols=0,
                slice_width=slice_width,
                expected=expected,
                tol=tol,
            )
        rhs = (
            torch.ones((n_slots,), dtype=torch.float64)
            if rhs_weights is None
            else rhs_weights.detach().cpu().to(torch.float64).reshape(n_slots)
        )

        def _load_slice(start: int, end: int) -> Tensor:
            idx = torch.tensor(slots[start:end], dtype=torch.long, device=self.warm_slab_u8.device)
            # Returns (slot_bytes, slice_len) float64 view for exact streaming fold
            return self.warm_slab_u8[idx].detach().cpu().to(torch.float64).T.contiguous()

        return wit_product_streaming_verify_fold(
            _load_slice,
            rhs,
            n_cols=n_slots,
            slice_width=slice_width,
            expected=expected,
            tol=tol,
        )


# ---------------------------------------------------------------------------
# QCPF v2.1.0 Module 25 (I8): Wit-Product <=36-Slice Streaming Verify Fold
# ---------------------------------------------------------------------------

WIT_PRODUCT_MAX_SLICE: int = 36


def wit_product_streaming_verify_fold(
    block_source: Tensor | Callable[[int, int], Tensor],
    rhs_vec: Tensor,
    *,
    n_cols: Optional[int] = None,
    slice_width: int = WIT_PRODUCT_MAX_SLICE,
    expected: Optional[Tensor] = None,
    tol: float = 1e-5,
) -> Dict[str, object]:
    """`Wit-Product` `<=36`-slice suffix-checkpoint streaming verification fold.

    Sweeps backward from `total_cols` down to `0` in blocks of width `<= 36`, holding ONLY
    `1` live slice block + `1` running accumulator in memory (constant peak VRAM/RAM).
    """
    w = int(slice_width)
    if not (1 <= w <= WIT_PRODUCT_MAX_SLICE):
        raise ValueError(f"slice_width must lie in [1, {WIT_PRODUCT_MAX_SLICE}], got {slice_width}.")
    rhs = rhs_vec.detach()
    if rhs.dim() != 1:
        raise ValueError(f"Expected 1D rhs_vec, got {tuple(rhs.shape)}.")
    if callable(block_source):
        total_cols = int(rhs.shape[0]) if n_cols is None else int(n_cols)
        if total_cols != int(rhs.shape[0]):
            raise ValueError(f"n_cols={total_cols} != len(rhs_vec)={int(rhs.shape[0])}.")
        loader: Callable[[int, int], Tensor] = block_source
    else:
        if block_source.dim() != 2:
            raise ValueError(f"Expected 2D matrix block_source, got {tuple(block_source.shape)}.")
        total_cols = int(block_source.shape[1]) if n_cols is None else int(n_cols)
        if total_cols != int(rhs.shape[0]) or total_cols > int(block_source.shape[1]):
            raise ValueError(f"block_source cols {int(block_source.shape[1])} incompatible with rhs len {int(rhs.shape[0])}.")
        mat_ref = block_source.detach()
        loader = lambda s, e: mat_ref[:, s:e]

    acc: Optional[Tensor] = None
    suffix_norms: List[float] = []
    n_slices = 0
    max_slice_cols = 0
    for end in range(total_cols, 0, -w):
        start = max(0, end - w)
        blk = loader(start, end)
        if blk.dim() != 2 or int(blk.shape[1]) != (end - start):
            raise ValueError(
                f"Loader slice [{start}:{end}] returned shape {tuple(blk.shape)}, expected cols={end - start}."
            )
        blk_d = blk.to(dtype=torch.float64)
        rhs_s = rhs[start:end].to(device=blk_d.device, dtype=torch.float64)
        contrib = torch.matmul(blk_d, rhs_s)
        acc = contrib if acc is None else (acc + contrib)
        suffix_norms.append(float(acc.norm().item()))
        max_slice_cols = max(max_slice_cols, end - start)
        n_slices += 1
        del blk, blk_d, contrib

    if acc is None:
        empty_blk = loader(0, 0)
        acc = torch.zeros((int(empty_blk.shape[0]),), dtype=torch.float64, device=rhs.device)

    max_abs_err = 0.0
    verified = True
    if expected is not None:
        exp_d = expected.detach().to(device=acc.device, dtype=torch.float64).reshape_as(acc)
        max_abs_err = float((acc - exp_d).abs().max().item()) if acc.numel() > 0 else 0.0
        verified = max_abs_err <= float(tol)

    return {
        "accumulator": acc,
        "n_slices": n_slices,
        "max_slice_cols": max_slice_cols,
        "peak_live_blocks": 1 if n_slices > 0 else 0,
        "suffix_checkpoints": suffix_norms,
        "max_abs_err": max_abs_err,
        "verified": verified,
    }
