# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Live 5-rung Whole-Brain Substrate 1.0 hardware scale benchmark (`mote v1.0.0`).

Measures live host hardware RAM/VRAM, pinned `2 MiB` slab DMA bandwidth (H2D/D2H GB/s),
`k_active = 512` (`131,072` firing neurons/tick) Mote step throughput, and codec precision /
pack-unpack throughput across all 5 scaling rungs without exceeding host memory.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch

from mote.cerebellum_4claw import (
    CEREBELLUM_MODE_SPARSE_TERNARY_6BIT,
    MarrAlbus4ClawCerebellum,
)
from mote.column_engine import SparseMoteColumnPool
from mote.column_spec import (
    HUMAN_CEREBELLUM_NEURONS,
    HUMAN_WHOLE_BRAIN_86_11B_NEURONS,
    MOTE_SUBSTRATE_VERSION,
    MOTE_V2_K_ACTIVE_MAX,
    PHASE1_TARGET_BRAIN_NEURONS,
    TILE_FORMAT_V2_FULL_NF4_86B,
    TILE_FORMAT_V3_GENOMIC_TERNARY,
    auto_select_whole_brain_tile_mode,
)
from mote.holon_store import EXTENT_ALIGN_BYTES
from mote.nf4 import pack_spinors_nf3_384b, unpack_spinors_nf3_384b
from mote.phase1_cluster import DualPCRamConfig
from mote.slab_pager import (
    MOTES_PER_COLD_EXTENT_V2,
    MOTES_PER_COLD_EXTENT_V3,
    pack_mote_batch_to_768b_v3,
    pack_mote_batch_to_1536b_v2,
    unpack_mote_batch_from_768b_v3,
    unpack_mote_batch_from_1536b_v2,
)

_GIB = 1024 ** 3


@dataclass(frozen=True)
class ScaleRungReport:
    rung: int
    name: str
    total_neurons: int
    hot_vram_neurons: int
    warm_cortex_neurons: int
    cerebellar_cells: int
    tile_format: str
    warm_bytes_per_neuron: int
    cerebellar_bytes_per_cell: float
    hot_vram_gib_required: float
    warm_ram_gib_required: float
    fits_current_2pc_128gib: bool
    fits_overnight_192gib: bool
    fits_solo_pc_128gib: bool
    est_prefetch_ms_per_2mib: float
    notes: str


def _detect_host_ram_gib() -> Dict[str, float]:
    meminfo = Path("/proc/meminfo")
    total_gib = 0.0
    avail_gib = 0.0
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "MemTotal:":
                total_gib = int(parts[1]) / (1024 ** 2)
            elif len(parts) >= 2 and parts[0] == "MemAvailable:":
                avail_gib = int(parts[1]) / (1024 ** 2)
    return {"total_gib": round(total_gib, 2), "available_gib": round(avail_gib, 2)}


def _bench_pinned_2mib_dma(device: torch.device, *, iters: int = 8) -> Dict[str, object]:
    """Measure live pinned 2 MiB hugepage slab H2D/D2H bandwidth (or CPU memcpy fallback)."""
    n_bytes = EXTENT_ALIGN_BYTES
    if device.type == "cuda" and torch.cuda.is_available():
        src = torch.randint(0, 256, (n_bytes,), dtype=torch.uint8, pin_memory=True)
        dst_gpu = torch.empty((n_bytes,), dtype=torch.uint8, device=device)
        dst_cpu = torch.empty((n_bytes,), dtype=torch.uint8, pin_memory=True)
        # Warm-up
        dst_gpu.copy_(src, non_blocking=False)
        dst_cpu.copy_(dst_gpu, non_blocking=False)
        torch.cuda.synchronize(device)

        t0 = time.perf_counter()
        for _ in range(iters):
            dst_gpu.copy_(src, non_blocking=False)
        torch.cuda.synchronize(device)
        dt_h2d = max(1e-9, time.perf_counter() - t0)

        t1 = time.perf_counter()
        for _ in range(iters):
            dst_cpu.copy_(dst_gpu, non_blocking=False)
        torch.cuda.synchronize(device)
        dt_d2h = max(1e-9, time.perf_counter() - t1)
        h2d_gbs = (iters * n_bytes) / dt_h2d / 1e9
        d2h_gbs = (iters * n_bytes) / dt_d2h / 1e9
        return {"backend": "cuda_pinned_2mib", "h2d_gb_s": round(h2d_gbs, 2), "d2h_gb_s": round(d2h_gbs, 2)}

    src = torch.randint(0, 256, (n_bytes,), dtype=torch.uint8)
    dst = torch.empty_like(src)
    t0 = time.perf_counter()
    for _ in range(iters):
        dst.copy_(src)
    dt = max(1e-9, time.perf_counter() - t0)
    bw = (iters * n_bytes) / dt / 1e9
    return {"backend": "cpu_memcpy_2mib", "h2d_gb_s": round(bw, 2), "d2h_gb_s": round(bw, 2)}


def _bench_k512_step(device: torch.device, *, steps_inner: int = 8, n_iters: int = 3) -> Dict[str, object]:
    """Measure live `k_active = 512` (131,072 neurons/tick) `v2` tile step latency."""
    pool = SparseMoteColumnPool(
        n_motes=MOTE_V2_K_ACTIVE_MAX,
        device=device,
        tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY,
        max_awake=MOTE_V2_K_ACTIVE_MAX,
    )
    try:
        active = torch.arange(MOTE_V2_K_ACTIVE_MAX, dtype=torch.int32, device=device)
        use_cuda = device.type == "cuda" and torch.cuda.is_available()
        # Warm-up
        pool.step_sparse(active, steps=steps_inner, use_cuda_kernel=use_cuda, validate_ids=False)
        if use_cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            res = pool.step_sparse(active, steps=steps_inner, use_cuda_kernel=use_cuda, validate_ids=False)
        if use_cuda:
            torch.cuda.synchronize(device)
        dt = max(1e-9, time.perf_counter() - t0)
        ms_tick = (dt / n_iters) * 1000.0
        return {
            "backend": f"{device.type}_v2_k512",
            "k_active": MOTE_V2_K_ACTIVE_MAX,
            "neurons_per_tick": MOTE_V2_K_ACTIVE_MAX * 256,
            "ms_per_tick": round(ms_tick, 3),
            "hz": round(1000.0 / max(1e-6, ms_tick), 2),
            "launch_rc": int(res.launch_rc),
        }
    finally:
        pool.control_plane.close()


def _bench_codecs(batch_motes: int = 64, *, device: torch.device | str = "cpu") -> Dict[str, object]:
    """Measure live pack/unpack throughput & precision across v2 1,536 B, v3 768 B & 6-bit cb."""
    dev = torch.device(device)
    use_cuda = dev.type == "cuda" and torch.cuda.is_available()
    gen = torch.Generator().manual_seed(20261231)
    b = int(batch_motes)
    psi = torch.randn((b, 256, 4), generator=gen, dtype=torch.float32)
    psi = psi / psi.norm(dim=-1, keepdim=True).clamp_min(1e-6) * math.sqrt(0.5)
    taps = torch.randint(0, 0x1000000, (b, 256), generator=gen, dtype=torch.int32)
    scales = torch.full((b, 8), 0.25, dtype=torch.float16)
    wo = torch.ones((b,), dtype=torch.float16)
    om = torch.linspace(0.6, 1.8, 256).unsqueeze(0).expand(b, 256).contiguous()
    area = torch.arange(b, dtype=torch.int32) % 64
    arch = torch.zeros((b,), dtype=torch.uint8)
    gens = torch.zeros((b,), dtype=torch.int32)

    # Device-native tensors for v3 Half-Address Split + 7-midpoint codec
    psi_d = psi.to(dev)
    taps_d = taps.to(dev)
    scales_d = scales.to(dev)
    wo_d = wo.to(dev)
    om_d = om.to(dev)
    area_d = area.to(dev)
    arch_d = arch.to(dev)
    gens_d = gens.to(dev)

    # NF3 spinor cosine similarity (device-native)
    p_nf3, sc_nf3 = pack_spinors_nf3_384b(psi_d)
    u_nf3 = unpack_spinors_nf3_384b(p_nf3, sc_nf3)
    nf3_cos = float(torch.nn.functional.cosine_similarity(psi_d.reshape(-1, 4), u_nf3.reshape(-1, 4), dim=-1).mean().item())

    # v2 1,536 B round-trip (warm-up + timed)
    _ = unpack_mote_batch_from_1536b_v2(
        pack_mote_batch_to_1536b_v2(
            psi_bx256x4=psi, scales_bx8_fp16=scales, w_out_scale_b_fp16=wo,
            omega_bx256=om, area_id_b=area, archetype_b=arch, generation_b=gens,
            nf4_taps_bx256_i32=taps,
        )
    )
    t0 = time.perf_counter()
    raw_v2 = pack_mote_batch_to_1536b_v2(
        psi_bx256x4=psi,
        scales_bx8_fp16=scales,
        w_out_scale_b_fp16=wo,
        omega_bx256=om,
        area_id_b=area,
        archetype_b=arch,
        generation_b=gens,
        nf4_taps_bx256_i32=taps,
    )
    unp_v2 = unpack_mote_batch_from_1536b_v2(raw_v2)
    dt_v2 = max(1e-9, time.perf_counter() - t0)
    v2_tap_exact = bool(torch.equal(unp_v2["nf4_taps_u32"], taps))

    # v3 768 B device-native round-trip (warm-up + synced timing)
    _ = unpack_mote_batch_from_768b_v3(
        pack_mote_batch_to_768b_v3(
            psi_bx256x4=psi_d, area_id_b=area_d, archetype_b=arch_d,
            generation_b=gens_d, w_out_scale_b_fp16=wo_d, omega_bx256=om_d,
            scales_bx8_fp16=scales_d, nf4_taps_bx256_i32=taps_d,
        )
    )
    if use_cuda:
        torch.cuda.synchronize(dev)
    t1 = time.perf_counter()
    v3_iters = 8 if use_cuda else 2
    for _ in range(v3_iters):
        raw_v3 = pack_mote_batch_to_768b_v3(
            psi_bx256x4=psi_d,
            area_id_b=area_d,
            archetype_b=arch_d,
            generation_b=gens_d,
            w_out_scale_b_fp16=wo_d,
            omega_bx256=om_d,
            scales_bx8_fp16=scales_d,
            nf4_taps_bx256_i32=taps_d,
        )
        _ = unpack_mote_batch_from_768b_v3(raw_v3)
    if use_cuda:
        torch.cuda.synchronize(dev)
    dt_v3 = max(1e-9, (time.perf_counter() - t1) / v3_iters)

    # Full 2 MiB v3 slab (2,730 Motes) round-trip throughput
    bs = MOTES_PER_COLD_EXTENT_V3
    psi_s = torch.randn((bs, 256, 4), generator=gen, dtype=torch.float32)
    psi_s = (psi_s / psi_s.norm(dim=-1, keepdim=True).clamp_min(1e-6) * math.sqrt(0.5)).to(dev)
    taps_s = torch.randint(0, 0x1000000, (bs, 256), generator=gen, dtype=torch.int32).to(dev)
    scales_s = torch.full((bs, 8), 0.25, dtype=torch.float16, device=dev)
    wo_s = torch.ones((bs,), dtype=torch.float16, device=dev)
    om_s = torch.linspace(0.6, 1.8, 256, device=dev).unsqueeze(0).expand(bs, 256).contiguous()
    area_s = (torch.arange(bs, dtype=torch.int32, device=dev) % 64)
    arch_s = torch.zeros((bs,), dtype=torch.uint8, device=dev)
    gens_s = torch.zeros((bs,), dtype=torch.int32, device=dev)
    _ = unpack_mote_batch_from_768b_v3(
        pack_mote_batch_to_768b_v3(
            psi_bx256x4=psi_s, area_id_b=area_s, archetype_b=arch_s, generation_b=gens_s,
            w_out_scale_b_fp16=wo_s, omega_bx256=om_s, scales_bx8_fp16=scales_s, nf4_taps_bx256_i32=taps_s,
        )
    )
    if use_cuda:
        torch.cuda.synchronize(dev)
    ts0 = time.perf_counter()
    raw_v3_s = pack_mote_batch_to_768b_v3(
        psi_bx256x4=psi_s, area_id_b=area_s, archetype_b=arch_s, generation_b=gens_s,
        w_out_scale_b_fp16=wo_s, omega_bx256=om_s, scales_bx8_fp16=scales_s, nf4_taps_bx256_i32=taps_s,
    )
    _ = unpack_mote_batch_from_768b_v3(raw_v3_s)
    if use_cuda:
        torch.cuda.synchronize(dev)
    dt_v3_slab = max(1e-9, time.perf_counter() - ts0)

    # 6-bit cerebellar pass (device-native)
    cb = MarrAlbus4ClawCerebellum(n_cells=65_536, cerebellum_mode=CEREBELLUM_MODE_SPARSE_TERNARY_6BIT, device=dev)
    mossy = torch.randn((64,), generator=gen).to(dev)
    _ = cb.forward_sparse(mossy)
    if use_cuda:
        torch.cuda.synchronize(dev)
    t2 = time.perf_counter()
    cb_out = cb.forward_sparse(mossy)
    if use_cuda:
        torch.cuda.synchronize(dev)
    dt_cb = max(1e-9, time.perf_counter() - t2)

    return {
        "nf3_spinor_cos": round(nf3_cos, 5),
        "v2_1536b_tap_exact": v2_tap_exact,
        "v2_1536b_mb_s": round((raw_v2.numel() * 2) / dt_v2 / 1e6, 1),
        "v3_768b_mb_s": round((raw_v3.numel() * 2) / dt_v3 / 1e6, 1),
        "v3_768b_slab_2mib_mb_s": round((raw_v3_s.numel() * 2) / dt_v3_slab / 1e6, 1),
        "v3_codec_device": str(dev),
        "v2_motes_per_2mib": MOTES_PER_COLD_EXTENT_V2,
        "v3_motes_per_2mib": MOTES_PER_COLD_EXTENT_V3,
        "cb_6bit_bytes_per_cell": cb.bytes_per_cell,
        "cb_6bit_storage_bytes_65k": cb.storage_bytes,
        "cb_6bit_fwd_ms": round(dt_cb * 1000.0, 3),
        "cb_6bit_finite": bool(torch.isfinite(cb_out["dentate_out"]).all().item()),
    }


def _compute_five_rungs(h2d_gb_s: float) -> List[ScaleRungReport]:
    bw = max(1.0, float(h2d_gb_s))
    ms_2mib = (EXTENT_ALIGN_BYTES / (bw * 1e9)) * 1000.0

    cur_2pc_ram = 109.0   # 2 x 64 GiB DDR usable
    ovr_192_ram = 173.0   # 128 + 64 = 192 GiB DDR usable
    solo_128_ram = 113.0  # 128 GiB DDR5 usable on 6upLabs PC
    hot_2x3090_gib = 41.0
    hot_2x3090_n = int(hot_2x3090_gib * _GIB) // 16  # 2,751,463,424
    hot_1x3090_n = int(20.5 * _GIB) // 16            # 1,375,731,712

    def _cb_gib(n_cb: int) -> float:
        return ((n_cb * 3 + 3) // 4) / _GIB

    r1_hot_gib = (2_200_000_000 * 16) / _GIB
    r2_warm_n = 6_380_000_000 - hot_2x3090_n
    r2_warm_gib = (r2_warm_n * 3) / _GIB
    r3_warm_n = PHASE1_TARGET_BRAIN_NEURONS - hot_2x3090_n
    r3_warm_gib = (r3_warm_n * 3) / _GIB + _cb_gib(2_000_000_000)

    r4_warm_n = PHASE1_TARGET_BRAIN_NEURONS - hot_2x3090_n
    r4_warm_gib = (r4_warm_n * 3) / _GIB + _cb_gib(HUMAN_CEREBELLUM_NEURONS)
    r4_solo1_gib = ((PHASE1_TARGET_BRAIN_NEURONS - hot_1x3090_n) * 3) / _GIB + _cb_gib(HUMAN_CEREBELLUM_NEURONS)

    r5_warm_gib = (r4_warm_n * 6) / _GIB + _cb_gib(HUMAN_CEREBELLUM_NEURONS)

    return [
        ScaleRungReport(
            rung=1,
            name="Raven/Parrot (2.20B, 100% VRAM)",
            total_neurons=2_200_000_000,
            hot_vram_neurons=2_200_000_000,
            warm_cortex_neurons=0,
            cerebellar_cells=0,
            tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY,
            warm_bytes_per_neuron=3,
            cerebellar_bytes_per_cell=0.75,
            hot_vram_gib_required=round(r1_hot_gib, 2),
            warm_ram_gib_required=0.0,
            fits_current_2pc_128gib=r1_hot_gib <= hot_2x3090_gib,
            fits_overnight_192gib=r1_hot_gib <= hot_2x3090_gib,
            fits_solo_pc_128gib=True,
            est_prefetch_ms_per_2mib=round(ms_2mib, 4),
            notes="100% resident in 2x3090 (41 GiB) VRAM at 16 B/n (0 B DDR); solo 1x3090 spills ~2.3 GiB warm.",
        ),
        ScaleRungReport(
            rung=2,
            name="Full Macaque (6.38B)",
            total_neurons=6_380_000_000,
            hot_vram_neurons=hot_2x3090_n,
            warm_cortex_neurons=r2_warm_n,
            cerebellar_cells=0,
            tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY,
            warm_bytes_per_neuron=3,
            cerebellar_bytes_per_cell=0.75,
            hot_vram_gib_required=hot_2x3090_gib,
            warm_ram_gib_required=round(r2_warm_gib, 2),
            fits_current_2pc_128gib=r2_warm_gib <= cur_2pc_ram,
            fits_overnight_192gib=r2_warm_gib <= ovr_192_ram,
            fits_solo_pc_128gib=True,
            est_prefetch_ms_per_2mib=round(ms_2mib, 4),
            notes="Full-NF4 option takes 20.28 GiB DDR; Genomic-Ternary takes 10.14 GiB.",
        ),
        ScaleRungReport(
            rung=3,
            name="Human Cortex + 2B Cerebellum (19.08B)",
            total_neurons=19_080_000_000,
            hot_vram_neurons=hot_2x3090_n,
            warm_cortex_neurons=r3_warm_n,
            cerebellar_cells=2_000_000_000,
            tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY,
            warm_bytes_per_neuron=3,
            cerebellar_bytes_per_cell=0.75,
            hot_vram_gib_required=hot_2x3090_gib,
            warm_ram_gib_required=round(r3_warm_gib, 2),
            fits_current_2pc_128gib=r3_warm_gib <= cur_2pc_ram,
            fits_overnight_192gib=r3_warm_gib <= ovr_192_ram,
            fits_solo_pc_128gib=True,
            est_prefetch_ms_per_2mib=round(ms_2mib, 4),
            notes="Full 17.08B human cortex/subcortex + 2.0B vocal/gaze cerebellum.",
        ),
        ScaleRungReport(
            rung=4,
            name="Whole Human Brain Genomic-Ternary (86.11B)",
            total_neurons=HUMAN_WHOLE_BRAIN_86_11B_NEURONS,
            hot_vram_neurons=hot_2x3090_n,
            warm_cortex_neurons=r4_warm_n,
            cerebellar_cells=HUMAN_CEREBELLUM_NEURONS,
            tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY,
            warm_bytes_per_neuron=3,
            cerebellar_bytes_per_cell=0.75,
            hot_vram_gib_required=hot_2x3090_gib,
            warm_ram_gib_required=round(r4_warm_gib, 2),
            fits_current_2pc_128gib=r4_warm_gib <= cur_2pc_ram,
            fits_overnight_192gib=r4_warm_gib <= ovr_192_ram,
            fits_solo_pc_128gib=r4_solo1_gib <= solo_128_ram,
            est_prefetch_ms_per_2mib=round(ms_2mib, 4),
            notes=f"Fits 2x64 GiB + 2x3090 (0 swap); solo 128 GiB 1x3090 = {r4_solo1_gib:.2f} GiB.",
        ),
        ScaleRungReport(
            rung=5,
            name="Whole Human Brain Full-NF4 + 0.75B cb (86.11B)",
            total_neurons=HUMAN_WHOLE_BRAIN_86_11B_NEURONS,
            hot_vram_neurons=hot_2x3090_n,
            warm_cortex_neurons=r4_warm_n,
            cerebellar_cells=HUMAN_CEREBELLUM_NEURONS,
            tile_format=auto_select_whole_brain_tile_mode(ovr_192_ram),
            warm_bytes_per_neuron=6,
            cerebellar_bytes_per_cell=0.75,
            hot_vram_gib_required=hot_2x3090_gib,
            warm_ram_gib_required=round(r5_warm_gib, 2),
            fits_current_2pc_128gib=r5_warm_gib <= cur_2pc_ram,
            fits_overnight_192gib=r5_warm_gib <= ovr_192_ram,
            fits_solo_pc_128gib=False,
            est_prefetch_ms_per_2mib=round(ms_2mib, 4),
            notes="Auto-selected when RAM >= 160 GiB (192 GiB = 128+64 has ~44.7 GiB headroom).",
        ),
    ]


def run_five_rung_scale_benchmark(
    *,
    device: Optional[str] = None,
    dma_iters: int = 8,
    codec_batch_motes: int = 64,
    step_iters: int = 3,
) -> Dict[str, object]:
    """Run live hardware microbenchmarks and evaluate all 5 Whole-Brain Substrate 1.0 rungs."""
    if int(dma_iters) < 1 or int(step_iters) < 1 or int(codec_batch_motes) < 1:
        raise ValueError("dma_iters, step_iters, and codec_batch_motes must all be >= 1.")
    dev_str = ("cuda:0" if torch.cuda.is_available() else "cpu") if device is None else str(device)
    dev = torch.device(dev_str)
    ram_info = _detect_host_ram_gib()
    vram_free_gib = 0.0
    vram_total_gib = 0.0
    if dev.type == "cuda" and torch.cuda.is_available():
        free_b, tot_b = torch.cuda.mem_get_info(dev.index or 0)
        vram_free_gib = round(free_b / _GIB, 2)
        vram_total_gib = round(tot_b / _GIB, 2)

    dma = _bench_pinned_2mib_dma(dev, iters=dma_iters)
    step = _bench_k512_step(dev, n_iters=step_iters)
    codecs = _bench_codecs(batch_motes=codec_batch_motes, device=dev)
    rungs = _compute_five_rungs(float(dma["h2d_gb_s"]))

    return {
        "device": dev_str,
        "host_ram": ram_info,
        "vram": {"free_gib": vram_free_gib, "total_gib": vram_total_gib},
        "auto_selected_mode_host": auto_select_whole_brain_tile_mode(ram_info["available_gib"]),
        "auto_selected_mode_192gib": auto_select_whole_brain_tile_mode(173.0),
        "dma_2mib": dma,
        "step_k512": step,
        "codecs": codecs,
        "dual_pc_configs": {
            "current_2pc_128gib": DualPCRamConfig.for_current_2pc_128gib_genomic_86b().sizing_report(),
            "asymmetric_192gib": DualPCRamConfig.for_asymmetric_192gib_full_nf4_86b().sizing_report(),
            "solo_pc_128gib": DualPCRamConfig.for_solo_single_pc_128gib_86b().sizing_report(),
        },
        "rungs": [asdict(r) for r in rungs],
    }


def format_five_rung_report(result: Dict[str, object]) -> str:
    """Format a compact console report for `python3 -m mote scale-bench`."""
    ram = result["host_ram"]
    vram = result["vram"]
    dma = result["dma_2mib"]
    step = result["step_k512"]
    cod = result["codecs"]
    lines = [
        f"[mote scale-bench v{MOTE_SUBSTRATE_VERSION}] device={result['device']} "
        f"RAM={ram['available_gib']:.1f}/{ram['total_gib']:.1f} GiB "
        f"VRAM={vram['free_gib']:.1f}/{vram['total_gib']:.1f} GiB",
        f"  DMA 2 MiB ({dma['backend']}): H2D={dma['h2d_gb_s']:.2f} GB/s D2H={dma['d2h_gb_s']:.2f} GB/s",
        f"  Step k=512 ({step['backend']}): {step['ms_per_tick']:.3f} ms/tick ({step['hz']:.1f} Hz, rc={step['launch_rc']})",
        f"  Codecs: NF3_cos={cod['nf3_spinor_cos']:.5f} v2_tap_exact={cod['v2_1536b_tap_exact']} "
        f"v2={cod['v2_1536b_mb_s']:.1f} MB/s v3_b64={cod['v3_768b_mb_s']:.1f} MB/s "
        f"v3_2mib={cod['v3_768b_slab_2mib_mb_s']:.1f} MB/s "
        f"cb_6b={cod['cb_6bit_bytes_per_cell']} B/cell ({cod['cb_6bit_fwd_ms']:.2f} ms)",
        "  rung | name | warm_GiB | 2x64 | 128+64 | solo128 | mode",
    ]
    for r in result["rungs"]:
        lines.append(
            f"  R{r['rung']} | {r['name']} | {r['warm_ram_gib_required']:6.2f} | "
            f"{str(r['fits_current_2pc_128gib']):5s} | {str(r['fits_overnight_192gib']):6s} | "
            f"{str(r['fits_solo_pc_128gib']):7s} | {r['tile_format']}"
        )
    return "\n".join(lines)
