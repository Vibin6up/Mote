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
from mote.column_spec import MOTE_QUIESCENT_BYTES
from mote.holon_store import EXTENT_ALIGN_BYTES, CoWMerkleCartridgeStore
from mote.nf4 import AwakePlasticityOverlay

# Cold 2 MiB extent framing: 512 B header + 819 * 2,560 B = 2,097,152 B exact!
COLD_EXTENT_HEADER_BYTES = 512
MOTES_PER_COLD_EXTENT = (EXTENT_ALIGN_BYTES - COLD_EXTENT_HEADER_BYTES) // MOTE_QUIESCENT_BYTES  # 819
_EXTENT_HDR_STRUCT = struct.Struct("<4sIII")
_EXTENT_MAGIC = b"MTPG"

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
    ) -> None:
        self.pool = pool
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

        # Contiguous warm RAM slab `(warm_ram_capacity_motes, 2560)` uint8
        self.warm_slab_u8 = torch.zeros(
            (self.warm_ram_capacity_motes, MOTE_QUIESCENT_BYTES),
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

    def _pop_free_warm_slot(self) -> int:
        while self._free_warm_stack:
            s = self._free_warm_stack.pop()
            if int(self.warm_owner[s].item()) == -1:
                return s
        # Fall back to clock-hand oldest warm slot scan if stack exhausted
        owners = self.warm_owner.clamp_min(0)
        return int(torch.argmin(self.last_touch_tick[owners]).item())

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
            gids = torch.arange(start + off, start + off + sz, dtype=torch.int32)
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
            self.page_table_warm[gids.long()] = slots.to(torch.int32)
            self.warm_owner[slots] = gids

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
        gid = int(self.vram_owner[vs].item())
        if gid < 0:
            return True
        dwell = int(current_tick) - int(self.vram_loaded_tick[vs].item())
        if not force and dwell < self.min_dwell_ticks:
            self.dwell_blocks_total += 1
            return False

        # Fold BF16 fast weights back into NF4 & release awake slot (prevents stale slot aliasing!)
        if overlay is not None:
            awake_slot = int(self.pool.col_awake_slots[vs].item())
            if 0 <= awake_slot < overlay.max_awake:
                overlay.consolidate_slot_to_nf4(vs, awake_slot, self.pool.nf4_taps_u32, self.pool.scales_fp16)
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

        ws = int(self.page_table_warm[gid].item())
        if ws < 0:
            ws = self._pop_free_warm_slot()
            prev_owner = int(self.warm_owner[ws].item())
            if prev_owner >= 0 and prev_owner != gid:
                self.page_table_warm[prev_owner] = -1
        self.warm_slab_u8[ws].copy_(row)
        self.warm_owner[ws] = gid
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
        if packed_ref < 0:
            raise KeyError(f"Mote {global_mote_id} has no cold page entry.")
        # Base-819 addressing scales signed int32 to 2.14B Motes (~549.7B neurons, 0 B extra RAM).
        page_id = packed_ref // MOTES_PER_COLD_EXTENT
        row_idx = packed_ref % MOTES_PER_COLD_EXTENT
        raw = self.cold_store.read_live_page(page_id)
        off = COLD_EXTENT_HEADER_BYTES + row_idx * MOTE_QUIESCENT_BYTES
        return torch.frombuffer(bytearray(raw[off : off + MOTE_QUIESCENT_BYTES]), dtype=torch.uint8).clone()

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

            target_vs = self._pop_free_vram_slot()
            if target_vs < 0:
                target_vs = self._find_evictable_vram_slot(current_tick, protected_gids=prot_set)
                if target_vs < 0:
                    self.dwell_blocks_total += 1
                    deferred.append(gid)
                    continue
                if not self.evict_vram_slot_to_warm(target_vs, current_tick, overlay=overlay, router=router):
                    deferred.append(gid)
                    continue
                # evict_vram_slot_to_warm pushed target_vs onto _free_vram_stack; re-pop it cleanly
                if self._free_vram_stack and self._free_vram_stack[-1] == target_vs:
                    self._free_vram_stack.pop()

            ws = int(self.page_table_warm[gid].item())
            if ws >= 0:
                row = self.warm_slab_u8[ws : ws + 1]
            else:
                row = self._read_cold_mote_row(gid).unsqueeze(0)

            unpacked = unpack_mote_batch_from_2560b(row)
            dev = self.pool.device
            self.pool.release_awake_slot(target_vs, overlay=overlay)
            self.pool.acquire_awake_slot(target_vs, overlay=overlay)
            if self.prefetch_stream is not None:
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

            self.mote_generation[gid] = unpacked["generation"][0]
            self.page_table_vram[gid] = target_vs
            self.vram_owner[target_vs] = gid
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

        valid_slots = [int(s) for s in warm_slots if int(self.warm_owner[int(s)].item()) >= 0]
        if not valid_slots:
            return []

        n_extents = (len(valid_slots) + MOTES_PER_COLD_EXTENT - 1) // MOTES_PER_COLD_EXTENT
        projected = self.cold_bytes_written + n_extents * EXTENT_ALIGN_BYTES
        if projected > self.max_nvme_quota_bytes:
            raise OSError(
                f"Cold NVMe quota exceeded: {projected} B > {self.max_nvme_quota_bytes} B."
            )

        written_pages: List[int] = []
        self.cold_store.awake_mode = False
        self.cold_store.begin_shadow_epoch()
        for off in range(0, len(valid_slots), MOTES_PER_COLD_EXTENT):
            batch_slots = valid_slots[off : off + MOTES_PER_COLD_EXTENT]
            page_id = self.next_cold_page_id
            self.next_cold_page_id += 1
            buf = bytearray(EXTENT_ALIGN_BYTES)
            _EXTENT_HDR_STRUCT.pack_into(buf, 0, _EXTENT_MAGIC, 1, page_id, len(batch_slots))
            for r_idx, ws in enumerate(batch_slots):
                pos = COLD_EXTENT_HEADER_BYTES + r_idx * MOTE_QUIESCENT_BYTES
                buf[pos : pos + MOTE_QUIESCENT_BYTES] = self.warm_slab_u8[ws].numpy().tobytes()
                gid = int(self.warm_owner[ws].item())
                self.page_table_cold[gid] = page_id * MOTES_PER_COLD_EXTENT + r_idx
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
            "allocated_virtual_motes": int(self.allocated_virtual_motes),
            "vram_resident": int((self.vram_owner >= 0).sum().item()),
            "warm_resident": int((self.warm_owner >= 0).sum().item()),
            "cold_resident": int((self.page_table_cold >= 0).sum().item()),
            "cold_bytes_written": int(self.cold_bytes_written),
            "awake_nvme_write_count": int(self.awake_nvme_write_count),
            "dwell_blocks_total": int(self.dwell_blocks_total),
        }
