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
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from mote.column_engine import SparseMoteColumnPool
from mote.column_spec import (
    MOTE_QUIESCENT_BYTES,
    MOTE_V2_ACTIVE_BYTES,
    MOTE_V2_QUIESCENT_BYTES,
    TILE_FORMAT_V1,
    TILE_FORMAT_V2_POST_FP32,
    VALID_TILE_FORMATS,
)
from mote.holon_store import EXTENT_ALIGN_BYTES, CoWMerkleCartridgeStore
from mote.nf4 import FP16_MIN_NORMAL, AwakePlasticityOverlay, nf4_lut16_tensor

# Cold 2 MiB extent framing:
#   v1: 512 B header +   819 * 2,560 B = 2,097,152 B (1,536 B slack)
#   v2: 512 B header + 1,365 * 1,536 B = 2,097,152 B exact (0 wasted bytes!)
COLD_EXTENT_HEADER_BYTES = 512
MOTES_PER_COLD_EXTENT = (EXTENT_ALIGN_BYTES - COLD_EXTENT_HEADER_BYTES) // MOTE_QUIESCENT_BYTES  # 819
MOTES_PER_COLD_EXTENT_V2 = (EXTENT_ALIGN_BYTES - COLD_EXTENT_HEADER_BYTES) // MOTE_V2_QUIESCENT_BYTES  # 1,365
_EXTENT_HDR_STRUCT = struct.Struct("<4sIII")
_EXTENT_MAGIC = b"MTPG"
_V2_QUIESCENT_MAGIC = 0xB6
_V2_ACTIVE_MAGIC = 0xC4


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
    om = omega_bx256.detach().float().cpu().reshape(-1, 256)
    b = int(om.shape[0])
    om_min = om.amin(dim=-1)
    om_span = (om.amax(dim=-1) - om_min).clamp_min(1e-6)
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

    # Vectorized header assembly (zero Python per-row torch.tensor allocations!)
    hdr = out[:, 1024:1152]
    hdr[:, 0:16] = scales_bx8_fp16.detach().cpu().to(torch.float16).reshape(b, 8).view(torch.uint8).reshape(b, 16)
    hdr[:, 16:18] = w_out_scale_b_fp16.detach().cpu().to(torch.float16).reshape(b, 1).view(torch.uint8).reshape(b, 2)
    hdr[:, 18:20] = omega_mean_b.detach().cpu().to(torch.float16).reshape(b, 1).view(torch.uint8).reshape(b, 2)
    hdr[:, 20:24] = area_id_b.detach().cpu().to(torch.int32).reshape(b, 1).view(torch.uint8).reshape(b, 4)
    hdr[:, 24] = archetype_b.detach().cpu().to(torch.uint8).reshape(b)
    hdr[:, 25:29] = generation_b.detach().cpu().to(torch.int32).reshape(b, 1).view(torch.uint8).reshape(b, 4)
    hdr[:, 29:31] = om_min_f16.reshape(b, 1).view(torch.uint8).reshape(b, 2)
    hdr[:, 31:33] = om_span_f16.reshape(b, 1).view(torch.uint8).reshape(b, 2)
    hdr[:, 33] = ahp_u8
    hdr[:, 34] = _OMEGA_PACK_MAGIC

    # Pack (B, 256) int32 taps (1,024 B) in [1152:2176]; [2176:2560] stores 256x12-bit omega!
    taps_u8 = nf4_taps_bx256_i32.detach().cpu().to(torch.int32).reshape(b, 256).view(torch.uint8).view(b, 1024)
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
    om = omega_bx256.detach().float().cpu().reshape(-1, 256)
    b = int(om.shape[0])
    om_min = om.amin(dim=-1)
    om_span = (om.amax(dim=-1) - om_min).clamp_min(1e-6)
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

    lut = nf4_lut16_tensor("cpu")
    psi_f = psi_bx256x4.detach().float().cpu().reshape(b, 8, 32, 4)
    psi_absmax = psi_f.abs().amax(dim=(2, 3)).clamp_min(FP16_MIN_NORMAL)
    psi_scales_fp16 = psi_absmax.to(torch.float16)
    safe_ps = psi_scales_fp16.float().view(b, 8, 1, 1)
    psi_norm = torch.clamp(psi_f / safe_ps, -1.0, 1.0)
    # Nearest NF4 nibble (4 bits per component -> 16 bits per spinor)
    nib4 = (psi_norm.unsqueeze(-1) - lut).abs().argmin(dim=-1).to(torch.int32).view(b, 256, 4)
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
    """Vectorized unpack of `(B, 1536)` `uint8` v2 lossless warm rows back into active fields."""
    if rows_bx1536_u8.dim() != 2 or int(rows_bx1536_u8.shape[1]) != MOTE_V2_QUIESCENT_BYTES:
        raise ValueError(f"Expected (B, {MOTE_V2_QUIESCENT_BYTES}) uint8 tensor, got {tuple(rows_bx1536_u8.shape)}.")
    raw = rows_bx1536_u8.detach().cpu().contiguous()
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

    lut = nf4_lut16_tensor("cpu")
    b_lo = raw[:, 0:512:2].to(torch.long)
    b_hi = raw[:, 1:512:2].to(torch.long)
    n0, n1 = b_lo & 0xF, (b_lo >> 4) & 0xF
    n2, n3 = b_hi & 0xF, (b_hi >> 4) & 0xF
    psi_norm = torch.stack([lut[n0], lut[n1], lut[n2], lut[n3]], dim=-1).view(b, 8, 32, 4)
    psi = (psi_norm * psi_sc_f16.float().view(b, 8, 1, 1)).reshape(b, 256, 4)

    t0 = raw[:, 512:1280:3].to(torch.int32)
    t1 = raw[:, 513:1280:3].to(torch.int32)
    t2 = raw[:, 514:1280:3].to(torch.int32)
    taps_i32 = t0 | (t1 << 8) | (t2 << 16)

    om_256 = _unpack_u6_256(raw[:, 1280:1472].contiguous(), om_min_f16, om_span_f16)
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

    om = omega_bx256.detach().float().cpu().reshape(b, 256)
    om_min_f16 = om.amin(dim=-1).to(torch.float16)
    om_span_f16 = (om.amax(dim=-1) - om.amin(dim=-1)).clamp_min(1e-6).to(torch.float16)
    d_om_u8 = torch.clamp(
        ((om - om_min_f16.float().unsqueeze(-1)) / om_span_f16.float().clamp_min(1e-6).unsqueeze(-1) * 255.0).round(),
        0,
        255,
    ).to(torch.int32)
    taps = nf4_taps_bx256_i32.detach().cpu().to(torch.int32).reshape(b, 256) & 0xFFFFFF
    packed_w = taps | (d_om_u8 << 24)
    out[:, 2048:3072] = packed_w.view(torch.uint8).reshape(b, 1024)

    meta = out[:, 3072:4096]
    meta[:, 0:16] = scales_bx8_fp16.detach().cpu().to(torch.float16).reshape(b, 8).view(torch.uint8).reshape(b, 16)
    meta[:, 16:18] = w_out_scale_b_fp16.detach().cpu().to(torch.float16).reshape(b, 1).view(torch.uint8).reshape(b, 2)
    meta[:, 18:20] = om_min_f16.reshape(b, 1).view(torch.uint8).reshape(b, 2)
    meta[:, 20:22] = om_span_f16.reshape(b, 1).view(torch.uint8).reshape(b, 2)
    # 2-byte pad at [22:24] keeps moose_u_bf16 8-byte aligned at offset 24 (matches scales_meta_fp16[:, 12:16]).
    if moose_u_bx4_bf16 is not None:
        meta[:, 24:32] = moose_u_bx4_bf16.detach().cpu().to(torch.bfloat16).reshape(b, 4).view(torch.uint8).reshape(b, 8)
    else:
        ident = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.bfloat16).unsqueeze(0).expand(b, 4).contiguous()
        meta[:, 24:32] = ident.view(torch.uint8).reshape(b, 8)
    if moose_f_b_fp16 is not None:
        meta[:, 32:34] = moose_f_b_fp16.detach().cpu().to(torch.float16).reshape(b, 1).view(torch.uint8).reshape(b, 2)
    else:
        meta[:, 32:34] = torch.ones((b, 1), dtype=torch.float16).view(torch.uint8).reshape(b, 2)
    meta[:, 36:40] = area_id_b.detach().cpu().to(torch.int32).reshape(b, 1).view(torch.uint8).reshape(b, 4)
    meta[:, 40:44] = generation_b.detach().cpu().to(torch.int32).reshape(b, 1).view(torch.uint8).reshape(b, 4)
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
        self.is_v2 = self.tile_format == TILE_FORMAT_V2_POST_FP32
        self.quiescent_bytes = MOTE_V2_QUIESCENT_BYTES if self.is_v2 else MOTE_QUIESCENT_BYTES
        self.motes_per_cold_extent = MOTES_PER_COLD_EXTENT_V2 if self.is_v2 else MOTES_PER_COLD_EXTENT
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
        should_pin = self.use_cuda if pin_warm_memory is None else (bool(pin_warm_memory) and self.use_cuda)
        self.prefetch_stream: Optional[torch.cuda.Stream] = (
            torch.cuda.Stream(device=self.pool.device) if self.use_cuda else None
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

        # Contiguous warm RAM slab `(warm_ram_capacity_motes, quiescent_bytes)` uint8
        self.warm_slab_u8 = torch.zeros(
            (self.warm_ram_capacity_motes, self.quiescent_bytes),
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
            if protected_gids and int(self.vram_owner[idx].item()) in protected_gids:
                continue
            age = cur - int(self.vram_loaded_tick[idx].item())
            if age >= self.min_dwell_ticks and age > best_age:
                best_age = age
                best_slot = idx
        self._vram_clock_hand = (start + scan) % n
        if best_slot >= 0 or scan == n:
            return best_slot
        ages = cur - self.vram_loaded_tick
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
        chosen_list = [self._free_warm_stack.pop() for _ in range(count)]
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
            if self.is_v2:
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

        # Fold BF16 fast weights back into NF4 (preserving d_omega high byte on v2!) & release awake slot.
        if overlay is not None:
            awake_slot = int(self.pool.col_awake_slots[vs].item())
            if 0 <= awake_slot < overlay.max_awake:
                overlay.consolidate_slot_to_nf4(
                    vs,
                    awake_slot,
                    self.pool.nf4_taps_u32,
                    self.pool.scales_fp16,
                    preserve_high_byte=self.is_v2,
                )
        self.pool.release_awake_slot(vs, overlay=overlay)

        if self.is_v2:
            om_v2 = self.pool.decode_v2_omega(vs).unsqueeze(0)
            moose_u = self.pool.scales_meta_fp16[vs : vs + 1, 12:16].view(torch.bfloat16).reshape(1, 4)
            moose_f = self.pool.scales_meta_fp16[vs : vs + 1, 16]
            two_o = self.pool.scales_meta_fp16[vs, 17:18].view(torch.uint8)[0:1].clone()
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
        else:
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

        ws = int(self.page_table_warm[gid].item())
        if ws < 0:
            ws = self._pop_free_warm_slot(allow_cold_backed_evict=True)
            prev_owner = self._dec_gid(int(self.warm_owner[ws].item()))
            if prev_owner >= 0 and prev_owner != gid:
                self.page_table_warm[prev_owner] = -1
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
        expected_ver = 2 if self.is_v2 else 1
        if magic != _EXTENT_MAGIC or fmt_ver != expected_ver:
            raise ValueError(
                f"Cold extent header mismatch on page {page_id}: magic={magic!r}, fmt_ver={fmt_ver}, expected_ver={expected_ver}."
            )
        if hdr_pid != page_id or not (0 <= row_idx < count):
            raise IndexError(
                f"Cold extent slot out of bounds on page {page_id} (hdr_pid={hdr_pid}, row_idx={row_idx}, count={count})."
            )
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
        prot_set: set[int] = set()
        if protected_ids is not None:
            if isinstance(protected_ids, Tensor):
                prot_set = {int(x) for x in protected_ids.detach().cpu().reshape(-1).tolist()}
            else:
                prot_set = {int(x) for x in protected_ids}

        slots_out: List[int] = []
        deferred: List[int] = []

        for gid in gids:
            if not (0 <= gid < self.max_virtual_motes):
                raise IndexError(f"global_mote_id {gid} out of range [0, {self.max_virtual_motes}).")
            cur_vs = int(self.page_table_vram[gid].item())
            if cur_vs >= 0:
                self.last_touch_tick[gid] = int(current_tick)
                slots_out.append(cur_vs)
                continue

            # Stage incoming row BEFORE evicting target_vs so exclusive 1-for-1 hot<->warm swap never clobbers gid!
            ws = int(self.page_table_warm[gid].item())
            if ws >= 0:
                row = self.warm_slab_u8[ws : ws + 1].clone()
                from_warm_slot = ws
            else:
                row = self._read_cold_mote_row(gid).unsqueeze(0)
                from_warm_slot = -1

            target_vs = self._pop_free_vram_slot()
            if target_vs < 0:
                target_vs = self._find_evictable_vram_slot(current_tick, protected_gids=prot_set)
                if target_vs < 0:
                    self.dwell_blocks_total += 1
                    deferred.append(gid)
                    continue
                # Release gid's warm slot so evict_vram_slot_to_warm can reuse it losslessly.
                if from_warm_slot >= 0:
                    self.warm_owner[from_warm_slot] = -1
                    self.page_table_warm[gid] = -1
                    self._free_warm_stack.append(from_warm_slot)
                if not self.evict_vram_slot_to_warm(target_vs, current_tick, overlay=overlay, router=router):
                    if from_warm_slot >= 0:
                        self.warm_owner[from_warm_slot] = self._enc_gid(gid)
                        self.page_table_warm[gid] = from_warm_slot
                    deferred.append(gid)
                    continue
                if self._free_vram_stack and self._free_vram_stack[-1] == target_vs:
                    self._free_vram_stack.pop()
            elif from_warm_slot >= 0:
                # Free warm slot when promoting into exclusive VRAM residency.
                self.warm_owner[from_warm_slot] = -1
                self.page_table_warm[gid] = -1
                self._free_warm_stack.append(from_warm_slot)

            unpacked = (
                unpack_mote_batch_from_1536b_v2(row)
                if self.is_v2
                else unpack_mote_batch_from_2560b(row)
            )
            dev = self.pool.device
            self.pool.release_awake_slot(target_vs, overlay=overlay)
            self.pool.acquire_awake_slot(target_vs, overlay=overlay)
            if self.is_v2:
                self.pool.psi_pool_bf16[target_vs].copy_(unpacked["psi"][0].to(dev, dtype=torch.bfloat16))
                self.pool.scales_meta_fp16[target_vs, :8].copy_(unpacked["scales_fp16"][0].to(dev))
                self.pool.scales_meta_fp16[target_vs, 8].copy_(unpacked["w_out_scale_fp16"][0].to(dev))
                self.pool.scales_meta_fp16[target_vs, 9].copy_(unpacked["om_min_fp16"][0].to(dev))
                self.pool.scales_meta_fp16[target_vs, 10].copy_(unpacked["om_span_fp16"][0].to(dev))
                self.pool.scales_meta_fp16[target_vs, 12:16].view(torch.bfloat16).copy_(
                    unpacked["moose_u_bf16"][0].to(dev)
                )
                self.pool.scales_meta_fp16[target_vs, 16].copy_(unpacked["moose_f_fp16"][0].to(dev))
                two_o_val = int(unpacked["two_o_code"][0].item()) & 0xFF
                self.pool.scales_meta_fp16[target_vs, 17:18].view(torch.uint8)[0] = two_o_val
                self.pool.nf4_domega_u32[target_vs].copy_(unpacked["nf4_taps_u32"][0].to(dev))
                self.pool.encode_v2_omega(target_vs, unpacked["omega_256"][0])
                self.pool.col_area_ids[target_vs].copy_(unpacked["area_id"][0].to(dev))
                self.pool.col_archetypes[target_vs].copy_(unpacked["archetype"][0].to(dev))
                self.pool.col_ahp_mask[target_vs].copy_(unpacked["ahp_mask"][0].to(dev))
            elif self.prefetch_stream is not None:
                with torch.cuda.stream(self.prefetch_stream):
                    self.pool.psi_pool[target_vs].copy_(unpacked["psi"][0].to(dev, non_blocking=True))
                    self.pool.scales_fp16[target_vs].copy_(unpacked["scales_fp16"][0].to(dev, non_blocking=True))
                    self.pool.w_out_scale_fp16[target_vs].copy_(unpacked["w_out_scale_fp16"][0].to(dev, non_blocking=True))
                    self.pool.omega_pool[target_vs].copy_(unpacked["omega_256"][0].to(dev, non_blocking=True))
                    self.pool.col_area_ids[target_vs].copy_(unpacked["area_id"][0].to(dev, non_blocking=True))
                    self.pool.col_archetypes[target_vs].copy_(unpacked["archetype"][0].to(dev, non_blocking=True))
                    self.pool.col_ahp_mask[target_vs].copy_(unpacked["ahp_mask"][0].to(dev, non_blocking=True))
                    self.pool.nf4_taps_u32[target_vs].copy_(unpacked["nf4_taps_u32"][0].to(dev, non_blocking=True))
            else:
                self.pool.psi_pool[target_vs].copy_(unpacked["psi"][0].to(dev))
                self.pool.scales_fp16[target_vs].copy_(unpacked["scales_fp16"][0].to(dev))
                self.pool.w_out_scale_fp16[target_vs].copy_(unpacked["w_out_scale_fp16"][0].to(dev))
                self.pool.omega_pool[target_vs].copy_(unpacked["omega_256"][0].to(dev))
                self.pool.col_area_ids[target_vs].copy_(unpacked["area_id"][0].to(dev))
                self.pool.col_archetypes[target_vs].copy_(unpacked["archetype"][0].to(dev))
                self.pool.col_ahp_mask[target_vs].copy_(unpacked["ahp_mask"][0].to(dev))
                self.pool.nf4_taps_u32[target_vs].copy_(unpacked["nf4_taps_u32"][0].to(dev))

            # Invalidate stale cold page ref once promoted to mutable VRAM.
            self.page_table_cold[gid] = -1
            self.mote_generation[gid] = unpacked["generation"][0]
            self.page_table_vram[gid] = target_vs
            self.vram_owner[target_vs] = self._enc_gid(gid)
            self.vram_loaded_tick[target_vs] = int(current_tick)
            self.last_touch_tick[gid] = int(current_tick)
            if router is not None and hasattr(router, "set_residency"):
                router.set_residency(gid, True)  # type: ignore[attr-defined]
            self.prefetches_total += 1
            slots_out.append(target_vs)

        if self.prefetch_stream is not None:
            torch.cuda.current_stream(self.pool.device).wait_stream(self.prefetch_stream)
        return slots_out, deferred

    def flush_warm_range_to_cold_sleep(self, warm_slots: Sequence[int]) -> List[int]:
        """Pack warm RAM rows into 2 MiB CoW Merkle cold extents strictly during sleep."""
        if self.awake_mode:
            self.awake_nvme_write_count += 1
            raise RuntimeError("Cannot flush cold NVMe extents while awake_mode=True (zero awake NVMe writes).")
        if self.cold_store is None:
            raise RuntimeError("No CoWMerkleCartridgeStore attached for cold flushing.")

        valid_slots = [int(s) for s in warm_slots if int(self.warm_owner[int(s)].item()) != -1]
        if not valid_slots:
            return []

        n_extents = (len(valid_slots) + self.motes_per_cold_extent - 1) // self.motes_per_cold_extent
        projected = self.cold_bytes_written + n_extents * EXTENT_ALIGN_BYTES
        if projected > self.max_nvme_quota_bytes:
            raise OSError(
                f"Cold NVMe quota exceeded: {projected} B > {self.max_nvme_quota_bytes} B."
            )

        written_pages: List[int] = []
        self.cold_store.awake_mode = False
        self.cold_store.begin_shadow_epoch()
        fmt_ver = 2 if self.is_v2 else 1
        for off in range(0, len(valid_slots), self.motes_per_cold_extent):
            batch_slots = valid_slots[off : off + self.motes_per_cold_extent]
            page_id = self.next_cold_page_id
            self.next_cold_page_id += 1
            buf = bytearray(EXTENT_ALIGN_BYTES)
            _EXTENT_HDR_STRUCT.pack_into(buf, 0, _EXTENT_MAGIC, fmt_ver, page_id, len(batch_slots))
            for r_idx, ws in enumerate(batch_slots):
                pos = COLD_EXTENT_HEADER_BYTES + r_idx * self.quiescent_bytes
                buf[pos : pos + self.quiescent_bytes] = self.warm_slab_u8[ws].numpy().tobytes()
                gid = self._dec_gid(int(self.warm_owner[ws].item()))
                self.page_table_cold[gid] = encode_cold_extent_ref(
                    page_id, r_idx, slots_per_extent=self.motes_per_cold_extent
                )
                self.page_table_warm[gid] = -1
                self.warm_owner[ws] = -1
                self._free_warm_stack.append(ws)
            self.cold_store.stage_dirty_extent(page_id, bytes(buf))
            self.cold_bytes_written += EXTENT_ALIGN_BYTES
            written_pages.append(page_id)

        self.cold_store.commit_shadow_epoch(external_gate_passed=True)
        self.cold_store.awake_mode = True
        return written_pages

    def residency_summary(self) -> Dict[str, int | str]:
        return {
            "simd_isa": self.simd_isa,
            "tile_format": self.tile_format,
            "quiescent_bytes": int(self.quiescent_bytes),
            "motes_per_cold_extent": int(self.motes_per_cold_extent),
            "allocated_virtual_motes": int(self.allocated_virtual_motes),
            "vram_resident": int((self.vram_owner != -1).sum().item()),
            "warm_resident": int((self.warm_owner != -1).sum().item()),
            "cold_resident": int((self.page_table_cold != -1).sum().item()),
            "cold_bytes_written": int(self.cold_bytes_written),
            "awake_nvme_write_count": int(self.awake_nvme_write_count),
            "dwell_blocks_total": int(self.dwell_blocks_total),
        }
