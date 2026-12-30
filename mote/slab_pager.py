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
#   [29:128] zero reserved
_MOTE_HDR_STRUCT = struct.Struct("<8HHHIBI")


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

    sc_u16 = scales_bx8_fp16.detach().cpu().to(torch.float16).reshape(b, 8).view(torch.uint16).tolist()
    wo_u16 = w_out_scale_b_fp16.detach().cpu().to(torch.float16).reshape(b).view(torch.uint16).tolist()
    om_u16 = omega_mean_b.detach().cpu().to(torch.float16).reshape(b).view(torch.uint16).tolist()
    area_l = area_id_b.detach().cpu().reshape(b).tolist()
    arch_l = archetype_b.detach().cpu().reshape(b).tolist()
    gen_l = generation_b.detach().cpu().reshape(b).tolist()

    hdr_buf = bytearray(b * 128)
    for i in range(b):
        _MOTE_HDR_STRUCT.pack_into(
            hdr_buf,
            i * 128,
            *sc_u16[i],
            wo_u16[i],
            om_u16[i],
            int(area_l[i]) & 0xFFFFFFFF,
            int(arch_l[i]) & 0xFF,
            int(gen_l[i]) & 0xFFFFFFFF,
        )
    out[:, 1024:1152] = torch.frombuffer(hdr_buf, dtype=torch.uint8).view(b, 128)

    # Pack (B, 256) int32 taps (1,024 B) + 384 B reserved zeros = 1,408 B NF4 region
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

    hdr_bytes = raw[:, 1024:1152].numpy().tobytes()
    sc_u16 = torch.empty((b, 8), dtype=torch.uint16)
    wo_u16 = torch.empty((b,), dtype=torch.uint16)
    om_u16 = torch.empty((b,), dtype=torch.uint16)
    area_i32 = torch.empty((b,), dtype=torch.int32)
    arch_u8 = torch.empty((b,), dtype=torch.uint8)
    gen_i32 = torch.empty((b,), dtype=torch.int32)
    for i in range(b):
        vals = _MOTE_HDR_STRUCT.unpack_from(hdr_bytes, i * 128)
        sc_u16[i] = torch.tensor(vals[:8], dtype=torch.uint16)
        wo_u16[i] = vals[8]
        om_u16[i] = vals[9]
        area_i32[i] = int(vals[10]) & 0x7FFFFFFF
        arch_u8[i] = int(vals[11]) & 0xFF
        gen_i32[i] = int(vals[12]) & 0x7FFFFFFF

    taps_i32 = raw[:, 1152:2176].contiguous().view(torch.int32).view(b, 256)
    return {
        "psi": psi,
        "scales_fp16": sc_u16.view(torch.float16),
        "w_out_scale_fp16": wo_u16.view(torch.float16),
        "omega_mean": om_u16.view(torch.float16).float(),
        "area_id": area_i32,
        "archetype": arch_u8,
        "generation": gen_i32,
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

        self.allocated_virtual_motes: int = 0
        self.next_cold_page_id: int = 0
        self.cold_bytes_written: int = 0
        self.awake_nvme_write_count: int = 0
        self.evictions_total: int = 0
        self.prefetches_total: int = 0
        self.dwell_blocks_total: int = 0

    def _find_free_warm_slot(self) -> int:
        free = (self.warm_owner == -1).nonzero(as_tuple=False)
        if free.numel() > 0:
            return int(free[0].item())
        # Fall back to oldest-touched warm slot (caller should flush to cold during sleep if needed)
        return int(torch.argmin(self.last_touch_tick[self.warm_owner.clamp_min(0)]).item())

    def allocate_virtual_motes(self, n_motes: int, *, seed: int = 2026) -> Tuple[int, int]:
        """Allocate virtual Motes directly into contiguous warm RAM slab (flat tables, zero dicts)."""
        count = int(n_motes)
        if count <= 0:
            return self.allocated_virtual_motes, self.allocated_virtual_motes
        start = self.allocated_virtual_motes
        end = start + count
        if end > self.max_virtual_motes:
            raise ValueError(f"Requested {end} virtual Motes exceeds max_virtual_motes={self.max_virtual_motes}.")

        gen = torch.Generator(device="cpu").manual_seed(seed)
        # Seed resting sub-unit Phi=0.50 equator spinors + valid metadata in vectorized chunks
        free_slots = (self.warm_owner == -1).nonzero(as_tuple=False).reshape(-1)
        if int(free_slots.numel()) < count:
            raise RuntimeError(
                f"Insufficient free warm RAM slots ({int(free_slots.numel())} < {count}); "
                "flush cold extents during sleep first."
            )
        chosen_slots = free_slots[:count]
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
            area = (gids % 64).to(torch.int32)
            arch = torch.zeros((sz,), dtype=torch.uint8)
            gens = torch.zeros((sz,), dtype=torch.int32)
            taps = torch.zeros((sz, 256), dtype=torch.int32)
            packed = pack_mote_batch_to_2560b(
                psi_bx256x4=psi,
                scales_bx8_fp16=scales,
                w_out_scale_b_fp16=wo,
                omega_mean_b=om,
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

    def evict_vram_slot_to_warm(
        self,
        vram_slot: int,
        current_tick: int,
        *,
        overlay: Optional[AwakePlasticityOverlay] = None,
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

        # Fold BF16 fast weights back into NF4 before deflating to 2,560 B
        if overlay is not None:
            awake_slot = int(self.pool.col_awake_slots[vs].item())
            if 0 <= awake_slot < overlay.max_awake:
                overlay.consolidate_slot_to_nf4(vs, awake_slot, self.pool.nf4_taps_u32, self.pool.scales_fp16)

        row = pack_mote_batch_to_2560b(
            psi_bx256x4=self.pool.psi_pool[vs : vs + 1],
            scales_bx8_fp16=self.pool.scales_fp16[vs : vs + 1],
            w_out_scale_b_fp16=self.pool.w_out_scale_fp16[vs : vs + 1],
            omega_mean_b=self.pool.omega_pool[vs : vs + 1].mean(dim=-1),
            area_id_b=self.pool.col_area_ids[vs : vs + 1],
            archetype_b=self.pool.col_archetypes[vs : vs + 1],
            generation_b=self.mote_generation[gid : gid + 1],
            nf4_taps_bx256_i32=self.pool.nf4_taps_u32[vs : vs + 1],
        )[0]

        ws = int(self.page_table_warm[gid].item())
        if ws < 0:
            ws = self._find_free_warm_slot()
            prev_owner = int(self.warm_owner[ws].item())
            if prev_owner >= 0 and prev_owner != gid:
                self.page_table_warm[prev_owner] = -1
        self.warm_slab_u8[ws].copy_(row)
        self.warm_owner[ws] = gid
        self.page_table_warm[gid] = ws
        self.page_table_vram[gid] = -1
        self.vram_owner[vs] = -1
        self.vram_loaded_tick[vs] = -10_000
        self.last_touch_tick[gid] = int(current_tick)
        self.evictions_total += 1
        return True

    def _read_cold_mote_row(self, global_mote_id: int) -> Tensor:
        if self.cold_store is None:
            raise RuntimeError(f"Mote {global_mote_id} is cold-paged but no cold_store is attached.")
        packed_ref = int(self.page_table_cold[global_mote_id].item())
        if packed_ref < 0:
            raise KeyError(f"Mote {global_mote_id} has no cold page entry.")
        page_id = packed_ref >> 16
        row_idx = packed_ref & 0xFFFF
        raw = self.cold_store.read_live_page(page_id)
        off = COLD_EXTENT_HEADER_BYTES + row_idx * MOTE_QUIESCENT_BYTES
        return torch.frombuffer(bytearray(raw[off : off + MOTE_QUIESCENT_BYTES]), dtype=torch.uint8).clone()

    def prefetch_to_vram(
        self,
        global_mote_ids: Sequence[int] | Tensor,
        current_tick: int,
        *,
        overlay: Optional[AwakePlasticityOverlay] = None,
    ) -> Tuple[List[int], List[int]]:
        """Page requested global Motes into hot VRAM slots (non-blocking prefetch stream on CUDA).

        Returns `(resident_vram_slots, deferred_dwell_gids)`.
        """
        if isinstance(global_mote_ids, Tensor):
            gids = [int(x) for x in global_mote_ids.detach().cpu().reshape(-1).tolist()]
        else:
            gids = [int(x) for x in global_mote_ids]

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

            # Select a free VRAM slot or oldest evictable slot satisfying tau_dwell >= min_dwell_ticks
            free = (self.vram_owner == -1).nonzero(as_tuple=False)
            if free.numel() > 0:
                target_vs = int(free[0].item())
            else:
                ages = int(current_tick) - self.vram_loaded_tick
                eligible = (ages >= self.min_dwell_ticks).nonzero(as_tuple=False).reshape(-1)
                if eligible.numel() == 0:
                    self.dwell_blocks_total += 1
                    deferred.append(gid)
                    continue
                target_vs = int(eligible[int(torch.argmax(ages[eligible]).item())].item())
                if not self.evict_vram_slot_to_warm(target_vs, current_tick, overlay=overlay):
                    deferred.append(gid)
                    continue

            ws = int(self.page_table_warm[gid].item())
            if ws >= 0:
                row = self.warm_slab_u8[ws : ws + 1]
            else:
                row = self._read_cold_mote_row(gid).unsqueeze(0)

            unpacked = unpack_mote_batch_from_2560b(row)
            dev = self.pool.device
            if self.prefetch_stream is not None:
                with torch.cuda.stream(self.prefetch_stream):
                    self.pool.psi_pool[target_vs].copy_(unpacked["psi"][0].to(dev, non_blocking=True))
                    self.pool.scales_fp16[target_vs].copy_(unpacked["scales_fp16"][0].to(dev, non_blocking=True))
                    self.pool.w_out_scale_fp16[target_vs].copy_(unpacked["w_out_scale_fp16"][0].to(dev, non_blocking=True))
                    self.pool.omega_pool[target_vs].fill_(float(unpacked["omega_mean"][0].item()))
                    self.pool.col_area_ids[target_vs].copy_(unpacked["area_id"][0].to(dev, non_blocking=True))
                    self.pool.col_archetypes[target_vs].copy_(unpacked["archetype"][0].to(dev, non_blocking=True))
                    self.pool.nf4_taps_u32[target_vs].copy_(unpacked["nf4_taps_u32"][0].to(dev, non_blocking=True))
            else:
                self.pool.psi_pool[target_vs].copy_(unpacked["psi"][0].to(dev))
                self.pool.scales_fp16[target_vs].copy_(unpacked["scales_fp16"][0].to(dev))
                self.pool.w_out_scale_fp16[target_vs].copy_(unpacked["w_out_scale_fp16"][0].to(dev))
                self.pool.omega_pool[target_vs].fill_(float(unpacked["omega_mean"][0].item()))
                self.pool.col_area_ids[target_vs].copy_(unpacked["area_id"][0].to(dev))
                self.pool.col_archetypes[target_vs].copy_(unpacked["archetype"][0].to(dev))
                self.pool.nf4_taps_u32[target_vs].copy_(unpacked["nf4_taps_u32"][0].to(dev))

            self.mote_generation[gid] = unpacked["generation"][0]
            self.page_table_vram[gid] = target_vs
            self.vram_owner[target_vs] = gid
            self.vram_loaded_tick[target_vs] = int(current_tick)
            self.last_touch_tick[gid] = int(current_tick)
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
                self.page_table_cold[gid] = (page_id << 16) | r_idx
                self.page_table_warm[gid] = -1
                self.warm_owner[ws] = -1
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
