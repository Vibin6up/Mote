# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Gyrencephalic k->2k mitotic budding, real 128B hibernate/wake & 3-timescale criticality."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mote.column_spec import (
    ToriSeedConfig,
    compute_learning_progress_curiosity,
    turrigiano_scale_step,
)
from mote.nf4 import AwakePlasticityOverlay, bud_nf4_zero_shock, unpack_mote_taps_nf4_u32
from mote.pkm_router import (
    ProductKeyThalamicRouter,
    deflate_mote_to_quiescent_2560b,
    inflate_quiescent_2560b_psi,
    pack_mote_header_128b,
    unpack_mote_header_128b,
)


def estimate_branching_ratio_mr(activity_trace: Tensor, max_lag: int = 4) -> float:
    """Subsampling-invariant multistep-regression branching ratio estimator (Wilting & Priesemann 2018)."""
    a = activity_trace.detach().float().reshape(-1)
    if a.numel() < max_lag + 8:
        return 0.99
    mu = a.mean()
    centered = a - mu
    var = float((centered * centered).mean().item())
    if var < 1e-10:
        return 0.0

    lags: List[float] = []
    log_rs: List[float] = []
    raw_rs: List[float] = []
    for k in range(1, max_lag + 1):
        cov = float((centered[:-k] * centered[k:]).mean().item())
        rk = cov / var
        if rk > 1e-4:
            lags.append(float(k))
            log_rs.append(math.log(rk))
            raw_rs.append(rk)
    if len(lags) == 0:
        return 0.0
    if len(lags) == 1:
        # Honest single-lag exponential decay (NEVER falsely reports 0.99!)
        return float(max(0.0, min(1.2, raw_rs[0] ** (1.0 / lags[0]))))

    mx = sum(lags) / len(lags)
    my = sum(log_rs) / len(log_rs)
    num = sum((x - mx) * (y - my) for x, y in zip(lags, log_rs))
    den = sum((x - mx) ** 2 for x in lags)
    if den < 1e-9:
        return float(max(0.0, min(1.2, raw_rs[0] ** (1.0 / lags[0]))))
    slope = max(-2.0, min(0.2, num / den))
    return float(math.exp(slope))


@dataclass
class MoteLifecycleRecord:
    col_id: int
    generation: int = 0
    age_ticks: int = 0
    last_routed_tick: int = 0
    err_ema_slow: float = 0.0
    err_ema_fast: float = 0.0
    phi_ema: float = 0.35
    is_awake: bool = True
    is_neonatal_core: bool = False
    sst_lateral_decorr: float = 0.0


@dataclass(frozen=True)
class GrowthTickReport:
    mitotic_splits: int
    hibernated_count: int
    awake_count: int
    quiescent_count: int
    total_motes: int
    estimated_sigma: float
    exc_gain: float


class GyrencephalicGrowthController:
    """Manages LP-gated zero-shock readout budding, lossless 128B hibernate/wake & criticality."""

    def __init__(
        self,
        *,
        max_awake_motes: int = 10_000,
        err_threshold: float = 0.25,
        lp_threshold: float = 0.015,
        mature_age_ticks: int = 4,
        omega_bounds: Tuple[float, float] = (0.5, 2.0),
        freq_break: float = 0.035,
        sigma_target: Tuple[float, float] = (0.98, 0.998),
        cfg: Optional[ToriSeedConfig] = None,
    ) -> None:
        self.cfg = cfg or ToriSeedConfig()
        self.max_awake_motes = int(max_awake_motes)
        self.err_threshold = float(err_threshold)
        self.lp_threshold = float(lp_threshold)
        self.mature_age_ticks = int(mature_age_ticks)
        self.omega_bounds = omega_bounds
        self.freq_break = float(freq_break)
        self.sigma_target = sigma_target

        self.records: Dict[int, MoteLifecycleRecord] = {}
        self.quiescent_blobs: Dict[int, bytes] = {}
        self.exc_gain: float = 1.0  # Direct excitatory coupling gain (coupled to j_scale / TRN)
        self.splits_total: int = 0
        self.hibernated_total: int = 0
        self.woken_total: int = 0
        self._activity_hist: List[float] = []
        self._free_awake_slots: List[int] = []
        self._next_col_id: int = 0
        self._awake_count: int = 0
        self.pager: Optional[object] = None
        self.arbor_seed_tokens: Tuple[object, ...] = ("S", "T", "T")
        self.last_arbor_certificate: Optional[FiniteSAlgebraCertificate] = None
        self.tick: int = 0

    def register_neonatal_seed(self, n_motes: int) -> None:
        for cid in range(n_motes):
            prev = self.records.get(cid)
            if prev is None or not prev.is_awake:
                self._awake_count += 1
            self.records[cid] = MoteLifecycleRecord(
                col_id=cid,
                generation=0,
                age_ticks=self.mature_age_ticks,
                last_routed_tick=0,
                is_awake=True,
                is_neonatal_core=True,
            )
        self._next_col_id = max(self._next_col_id, n_motes)

    @property
    def awake_count(self) -> int:
        return self._awake_count

    @property
    def quiescent_count(self) -> int:
        return max(0, len(self.records) - self._awake_count)

    def hibernate_lru_warm_motes(
        self,
        psi_pool: Tensor,
        nf4_taps_u32: Tensor,
        scales_fp16: Tensor,
        w_out_scale_fp16: Tensor,
        omega_pool: Optional[Tensor],
        col_area_ids: Tensor,
        col_archetypes: Tensor,
        count: int,
        *,
        col_awake_slots: Optional[Tensor] = None,
        overlay: Optional[AwakePlasticityOverlay] = None,
        router: Optional[ProductKeyThalamicRouter] = None,
        pool: Optional[object] = None,
        col_ahp_mask: Optional[Tensor] = None,
        pager: Optional[object] = None,
        protected_gids: Optional[set[int]] = None,
    ) -> int:
        """Losslessly consolidate BF16 delta, pack full 256x12b omega + ahp_mask into 2,560 B (or 1,536 B on v2)."""
        if count <= 0:
            return 0
        pager_obj = pager if pager is not None else self.pager
        prot = protected_gids or set()
        candidates = [
            r for r in self.records.values() if r.is_awake and not r.is_neonatal_core and r.col_id not in prot
        ]
        if not candidates:
            candidates = [r for r in self.records.values() if r.is_awake and r.col_id not in prot]
        candidates.sort(key=lambda r: (r.last_routed_tick, r.age_ticks))

        if pager_obj is not None and hasattr(pager_obj, "evict_vram_slot_to_warm"):
            hibernated = 0
            for rec in candidates:
                if hibernated >= count:
                    break
                cid = rec.col_id
                if not (0 <= cid < pager_obj.max_virtual_motes):  # type: ignore[attr-defined]
                    continue
                vs = int(pager_obj.page_table_vram[cid].item())  # type: ignore[attr-defined]
                if vs < 0:
                    continue
                ok = pager_obj.evict_vram_slot_to_warm(  # type: ignore[attr-defined]
                    vs, self.tick, overlay=overlay, router=router, force=True
                )
                if ok:
                    if rec.is_awake:
                        rec.is_awake = False
                        self._awake_count = max(0, self._awake_count - 1)
                    self.hibernated_total += 1
                    hibernated += 1
            return hibernated

        from mote.slab_pager import (
            is_hybrid_nf4_area,
            pack_mote_batch_to_768b_v3,
            pack_mote_batch_to_1536b_v2,
            pack_mote_batch_to_2560b,
        )

        pool_fmt = str(getattr(pool, "tile_format", "")) if pool is not None else ""
        is_v2 = bool(getattr(pool, "is_v2", False)) or (omega_pool is None)

        hibernated = 0
        for rec in candidates[:count]:
            cid = rec.col_id
            if cid < psi_pool.shape[0]:
                # 1. Consolidate pending BF16 fast weights before hibernation & release slot via pool
                if col_awake_slots is not None and overlay is not None:
                    slot = int(col_awake_slots[cid].item())
                    if slot >= 0:
                        overlay.consolidate_slot_to_nf4(
                            cid, slot, nf4_taps_u32, scales_fp16, preserve_high_byte=is_v2
                        )
                        if pool is not None and hasattr(pool, "release_awake_slot"):
                            pool.release_awake_slot(cid, overlay=overlay)  # type: ignore[attr-defined]
                        else:
                            col_awake_slots[cid] = -1
                            self._free_awake_slots.append(slot)

                # 2. Pack full 2,560 B (v1) or 1,536 B (v2) row preserving scales, omega & ahp_mask
                ahp_t = (
                    col_ahp_mask[cid : cid + 1]
                    if col_ahp_mask is not None
                    else torch.zeros((1,), dtype=torch.uint8, device=psi_pool.device)
                )
                if is_v2:
                    if omega_pool is not None:
                        om_vec = omega_pool[cid : cid + 1]
                    elif pool is not None and hasattr(pool, "decode_v2_omega"):
                        om_vec = pool.decode_v2_omega(cid).unsqueeze(0)  # type: ignore[attr-defined]
                    else:
                        om_vec = torch.ones((1, 256), dtype=torch.float32, device=psi_pool.device)
                    meta = getattr(pool, "scales_meta_fp16", None)
                    moose_u = meta[cid : cid + 1, 12:16].contiguous().view(torch.bfloat16) if meta is not None else None
                    moose_f = meta[cid : cid + 1, 16] if meta is not None else None
                    two_o = meta[cid : cid + 1, 17:18].contiguous().view(torch.uint8)[:, 0] if meta is not None else None
                    use_v3_row = (pool_fmt == "v3_genomic_ternary") or (
                        pool_fmt == "v3_hybrid_pfc_nf4" and not is_hybrid_nf4_area(int(col_area_ids[cid].item()))
                    )
                    if use_v3_row:
                        packed = pack_mote_batch_to_768b_v3(
                            psi_bx256x4=psi_pool[cid : cid + 1],
                            area_id_b=col_area_ids[cid : cid + 1],
                            archetype_b=col_archetypes[cid : cid + 1],
                            generation_b=torch.tensor([rec.generation], dtype=torch.int32),
                            w_out_scale_b_fp16=w_out_scale_fp16[cid : cid + 1],
                            omega_bx256=om_vec,
                            scales_bx8_fp16=scales_fp16[cid : cid + 1],
                            nf4_taps_bx256_i32=nf4_taps_u32[cid : cid + 1] & 0xFFFFFF,
                            ahp_mask_b=ahp_t,
                            moose_u_bx4_bf16=moose_u,
                            moose_f_b_fp16=moose_f,
                            two_o_code_b=two_o,
                        )
                    else:
                        packed = pack_mote_batch_to_1536b_v2(
                            psi_bx256x4=psi_pool[cid : cid + 1],
                            scales_bx8_fp16=scales_fp16[cid : cid + 1],
                            w_out_scale_b_fp16=w_out_scale_fp16[cid : cid + 1],
                            omega_bx256=om_vec,
                            area_id_b=col_area_ids[cid : cid + 1],
                            archetype_b=col_archetypes[cid : cid + 1],
                            generation_b=torch.tensor([rec.generation], dtype=torch.int32),
                            nf4_taps_bx256_i32=nf4_taps_u32[cid : cid + 1],
                            ahp_mask_b=ahp_t,
                            moose_u_bx4_bf16=moose_u,
                            moose_f_b_fp16=moose_f,
                            two_o_code_b=two_o,
                        )
                else:
                    assert omega_pool is not None
                    packed = pack_mote_batch_to_2560b(
                        psi_bx256x4=psi_pool[cid : cid + 1],
                        scales_bx8_fp16=scales_fp16[cid : cid + 1],
                        w_out_scale_b_fp16=w_out_scale_fp16[cid : cid + 1],
                        omega_mean_b=omega_pool[cid : cid + 1].float().mean(dim=-1),
                        omega_bx256=omega_pool[cid : cid + 1],
                        area_id_b=col_area_ids[cid : cid + 1],
                        archetype_b=col_archetypes[cid : cid + 1],
                        generation_b=torch.tensor([rec.generation], dtype=torch.int32),
                        ahp_mask_b=ahp_t,
                        nf4_taps_bx256_i32=nf4_taps_u32[cid : cid + 1],
                    )
                self.quiescent_blobs[cid] = packed[0].numpy().tobytes()
            if rec.is_awake:
                self._awake_count = max(0, self._awake_count - 1)
            rec.is_awake = False
            if router is not None:
                router.set_residency(cid, False)
            self.hibernated_total += 1
            hibernated += 1
        return hibernated

    def wake_mote(
        self,
        col_id: int,
        *,
        psi_pool: Tensor,
        nf4_taps_u32: Tensor,
        scales_fp16: Tensor,
        w_out_scale_fp16: Tensor,
        omega_pool: Optional[Tensor],
        col_area_ids: Tensor,
        col_archetypes: Tensor,
        router: Optional[ProductKeyThalamicRouter] = None,
        pool: Optional[object] = None,
        overlay: Optional[AwakePlasticityOverlay] = None,
        col_ahp_mask: Optional[Tensor] = None,
        pager: Optional[object] = None,
    ) -> bool:
        """Inflate a 2,560 B (v1) or 1,536 B (v2) quiescent Mote back into VRAM."""
        cid = int(col_id)
        pager_obj = pager if pager is not None else self.pager
        blob = self.quiescent_blobs.pop(cid, None)
        if blob is None:
            if pager_obj is not None and 0 <= cid < pager_obj.max_virtual_motes:  # type: ignore[attr-defined]
                if int(pager_obj.page_table_vram[cid].item()) >= 0:  # type: ignore[attr-defined]
                    return True
                slots, _ = pager_obj.prefetch_to_vram(  # type: ignore[attr-defined]
                    [cid], self.tick, overlay=overlay, router=router
                )
                if slots:
                    rec = self.records.get(cid)
                    if rec is not None:
                        if not rec.is_awake:
                            rec.is_awake = True
                            self._awake_count += 1
                        rec.last_routed_tick = self.tick
                    self.woken_total += 1
                    return True
            return False
        is_v2 = bool(getattr(pool, "is_v2", False)) or (omega_pool is None)
        if len(blob) == 768:
            from mote.slab_pager import unpack_mote_batch_from_768b_v3

            raw_row = torch.frombuffer(bytearray(blob), dtype=torch.uint8).view(1, 768)
            unpacked = unpack_mote_batch_from_768b_v3(raw_row)
            psi_pool[cid].copy_(unpacked["psi"][0].to(dtype=psi_pool.dtype, device=psi_pool.device))
            if is_v2 and "nf4_domega_u32" in unpacked:
                nf4_taps_u32[cid].copy_(unpacked["nf4_domega_u32"][0].to(nf4_taps_u32.device))
            else:
                nf4_taps_u32[cid].copy_(unpacked["nf4_taps_u32"][0].to(nf4_taps_u32.device) & 0xFFFFFF)
            scales_fp16[cid].copy_(unpacked["scales_fp16"][0].to(scales_fp16.device))
            w_out_scale_fp16[cid] = unpacked["w_out_scale_fp16"][0].to(w_out_scale_fp16.device)
            meta = getattr(pool, "scales_meta_fp16", None)
            if meta is not None:
                meta[cid, 9] = unpacked["om_min_fp16"][0].to(meta.device)
                meta[cid, 10] = unpacked["om_span_fp16"][0].to(meta.device)
                meta[cid, 12:16].view(torch.bfloat16).copy_(unpacked["moose_u_bf16"][0].to(meta.device))
                meta[cid, 16] = unpacked["moose_f_fp16"][0].to(meta.device)
                meta[cid, 17:18].view(torch.uint8)[0] = unpacked["two_o_code"][0].to(meta.device)
            if not is_v2 and omega_pool is not None:
                omega_pool[cid].copy_(unpacked["omega_256"][0].to(omega_pool.device))
            elif is_v2 and "nf4_domega_u32" not in unpacked and pool is not None and hasattr(pool, "encode_v2_omega"):
                pool.encode_v2_omega(cid, unpacked["omega_256"][0].to(nf4_taps_u32.device))  # type: ignore[attr-defined]
        elif len(blob) == 1536:
            from mote.slab_pager import unpack_mote_batch_from_1536b_v2

            raw_row = torch.frombuffer(bytearray(blob), dtype=torch.uint8).view(1, 1536)
            unpacked = unpack_mote_batch_from_1536b_v2(raw_row)
            psi_pool[cid].copy_(unpacked["psi"][0].to(dtype=psi_pool.dtype, device=psi_pool.device))
            if is_v2 and "nf4_domega_u32" in unpacked:
                nf4_taps_u32[cid].copy_(unpacked["nf4_domega_u32"][0].to(nf4_taps_u32.device))
            else:
                nf4_taps_u32[cid].copy_(unpacked["nf4_taps_u32"][0].to(nf4_taps_u32.device) & 0xFFFFFF)
            scales_fp16[cid].copy_(unpacked["scales_fp16"][0].to(scales_fp16.device))
            w_out_scale_fp16[cid] = unpacked["w_out_scale_fp16"][0].to(w_out_scale_fp16.device)
            meta = getattr(pool, "scales_meta_fp16", None)
            if meta is not None:
                meta[cid, 9] = unpacked["om_min_fp16"][0].to(meta.device)
                meta[cid, 10] = unpacked["om_span_fp16"][0].to(meta.device)
                meta[cid, 12:16].view(torch.bfloat16).copy_(unpacked["moose_u_bf16"][0].to(meta.device))
                meta[cid, 16] = unpacked["moose_f_fp16"][0].to(meta.device)
                meta[cid, 17:18].view(torch.uint8)[0] = unpacked["two_o_code"][0].to(meta.device)
            if not is_v2 and omega_pool is not None:
                omega_pool[cid].copy_(unpacked["omega_256"][0].to(omega_pool.device))
            elif is_v2 and "nf4_domega_u32" not in unpacked and pool is not None and hasattr(pool, "encode_v2_omega"):
                pool.encode_v2_omega(cid, unpacked["omega_256"][0].to(nf4_taps_u32.device))  # type: ignore[attr-defined]
        else:
            from mote.slab_pager import unpack_mote_batch_from_2560b

            raw_row = torch.frombuffer(bytearray(blob), dtype=torch.uint8).view(1, 2560)
            unpacked = unpack_mote_batch_from_2560b(raw_row)
            psi_pool[cid].copy_(unpacked["psi"][0].to(dtype=psi_pool.dtype, device=psi_pool.device))
            nf4_taps_u32[cid].copy_(unpacked["nf4_taps_u32"][0].to(nf4_taps_u32.device))
            scales_fp16[cid].copy_(unpacked["scales_fp16"][0].to(scales_fp16.device))
            w_out_scale_fp16[cid] = unpacked["w_out_scale_fp16"][0].to(w_out_scale_fp16.device)
            assert omega_pool is not None
            omega_pool[cid].copy_(unpacked["omega_256"][0].to(omega_pool.device))
        col_area_ids[cid] = unpacked["area_id"][0].to(col_area_ids.device)
        col_archetypes[cid] = unpacked["archetype"][0].to(col_archetypes.device)
        if col_ahp_mask is not None:
            col_ahp_mask[cid] = unpacked["ahp_mask"][0].to(col_ahp_mask.device)
        if pool is not None and hasattr(pool, "acquire_awake_slot"):
            pool.acquire_awake_slot(cid, overlay=overlay)  # type: ignore[attr-defined]
        rec = self.records.get(cid)
        if rec is not None:
            rec.generation = int(unpacked["generation"][0].item())
            if not rec.is_awake:
                self._awake_count += 1
            rec.is_awake = True
            rec.last_routed_tick = self.tick
        if router is not None:
            router.set_residency(cid, True)
        self.woken_total += 1
        return True

    def step_lifecycle(
        self,
        *,
        active_ids: List[int],
        pred_errors: Dict[int, float],
        phi_means: Dict[int, float],
        psi_pool: Tensor,
        nf4_taps_u32: Tensor,
        scales_fp16: Tensor,
        w_out_scale_fp16: Tensor,
        omega_pool: Optional[Tensor],
        col_area_ids: Tensor,
        col_archetypes: Tensor,
        col_awake_slots: Optional[Tensor] = None,
        overlay: Optional[AwakePlasticityOverlay] = None,
        router: Optional[ProductKeyThalamicRouter] = None,
        pkm_specializer: Optional[object] = None,
        pool: Optional[object] = None,
        col_ahp_mask: Optional[Tensor] = None,
        pager: Optional[object] = None,
        sentinel_ids: Optional[List[int]] = None,
        max_splits_per_tick: int = 8,
    ) -> GrowthTickReport:
        """Advance ages, update LP EMAs, run zero-shock readout budding, hibernate & criticality."""
        self.tick += 1
        pager_obj = pager if pager is not None else self.pager
        is_v2 = bool(getattr(pool, "is_v2", False)) or (omega_pool is None)
        capacity = psi_pool.shape[0]

        def _phys_slot(gid: int) -> int:
            if pager_obj is not None and hasattr(pager_obj, "page_table_vram"):
                if 0 <= gid < pager_obj.max_virtual_motes:  # type: ignore[attr-defined]
                    return int(pager_obj.page_table_vram[gid].item())  # type: ignore[attr-defined]
                return -1
            return gid if 0 <= gid < capacity else -1

        for rec in self.records.values():
            if rec.is_awake:
                rec.age_ticks += 1

        # Sample activity on a fixed sentinel subsample when provided (subsampling-invariant!)
        if sentinel_ids:
            vals = [phi_means[s] for s in sentinel_ids if s in phi_means]
        else:
            vals = list(phi_means.values())
        if vals:
            self._activity_hist.append(sum(vals) / len(vals))
            if len(self._activity_hist) > 128:
                self._activity_hist.pop(0)

        bud_candidates: List[MoteLifecycleRecord] = []
        turr_cids: List[int] = []
        turr_phis: List[float] = []
        n_w_out = int(w_out_scale_fp16.shape[0])
        for cid in active_ids:
            rec = self.records.get(cid)
            if rec is None or not rec.is_awake:
                continue
            rec.last_routed_tick = self.tick
            err = max(0.0, float(pred_errors.get(cid, 0.0)))
            phi = float(phi_means.get(cid, rec.phi_ema))
            rec.err_ema_fast = 0.70 * rec.err_ema_fast + 0.30 * err
            rec.err_ema_slow = 0.92 * rec.err_ema_slow + 0.08 * err
            rec.phi_ema = 0.90 * rec.phi_ema + 0.10 * phi

            ps = _phys_slot(cid)
            if 0 <= ps < n_w_out:
                turr_cids.append(ps)
                turr_phis.append(rec.phi_ema)

            # Pure-float Learning Progress (matches compute_learning_progress_curiosity with zero GPU allocations)
            lp = max(0.0, rec.err_ema_slow - rec.err_ema_fast)
            if (
                rec.age_ticks >= self.mature_age_ticks
                and rec.err_ema_fast >= self.err_threshold
                and lp >= self.lp_threshold
            ):
                bud_candidates.append(rec)

        # Single batched closed-loop Turrigiano homeostasis update (D1 = Option A: post-scale output target=0.50)
        if turr_cids:
            idx_t = torch.tensor(turr_cids, dtype=torch.long, device=w_out_scale_fp16.device)
            phi_t = torch.tensor(turr_phis, dtype=torch.float32, device=w_out_scale_fp16.device)
            eff_out_activity = phi_t * w_out_scale_fp16[idx_t].float()
            w_out_scale_fp16[idx_t] = turrigiano_scale_step(
                w_out_scale_fp16[idx_t],
                eff_out_activity,
                phi_target=0.50,
                kappa=0.04,
            )

        splits = 0
        hibernated = 0
        if bud_candidates:
            arbor_cert = certify_productive_arbor_seed(
                has_i=True,
                has_b=True,
                has_c=True,
                has_k=False,
                term_tokens=self.arbor_seed_tokens,
            )
            self.last_arbor_certificate = arbor_cert
            if not (
                arbor_cert.reversible_branching_capable
                and arbor_cert.s_algebra_sound
                and arbor_cert.morphology == "dendritic"
            ):
                bud_candidates = []
        for parent in bud_candidates[:max_splits_per_tick]:
            pid = parent.col_id
            p_phys = _phys_slot(pid)
            if p_phys < 0:
                continue
            if pager_obj is not None and hasattr(pager_obj, "reserve_budded_child_slot"):
                if pager_obj.allocated_virtual_motes >= pager_obj.max_virtual_motes:  # type: ignore[attr-defined]
                    break
                if self.awake_count >= self.max_awake_motes:
                    hibernated += self.hibernate_lru_warm_motes(
                        psi_pool,
                        nf4_taps_u32,
                        scales_fp16,
                        w_out_scale_fp16,
                        omega_pool,
                        col_area_ids,
                        col_archetypes,
                        count=1,
                        col_awake_slots=col_awake_slots,
                        overlay=overlay,
                        router=router,
                        pool=pool,
                        col_ahp_mask=col_ahp_mask,
                        pager=pager_obj,
                        protected_gids={pid},
                    )
                p_phys = _phys_slot(pid)
                if p_phys < 0:
                    continue
                if col_awake_slots is not None and overlay is not None:
                    p_slot = int(col_awake_slots[p_phys].item())
                    if p_slot >= 0:
                        overlay.consolidate_slot_to_nf4(
                            p_phys, p_slot, nf4_taps_u32, scales_fp16, preserve_high_byte=is_v2
                        )
                reserved = pager_obj.reserve_budded_child_slot(  # type: ignore[attr-defined]
                    self.tick, overlay=overlay, router=router, protected_gids={pid}
                )
                if reserved is None:
                    break
                child_id, c_phys = reserved
                self._next_col_id = max(self._next_col_id, child_id + 1)
                p_phys = _phys_slot(pid)
                if p_phys < 0:
                    continue
            else:
                if self._next_col_id >= capacity:
                    break
                if self.awake_count >= self.max_awake_motes:
                    hibernated += self.hibernate_lru_warm_motes(
                        psi_pool,
                        nf4_taps_u32,
                        scales_fp16,
                        w_out_scale_fp16,
                        omega_pool,
                        col_area_ids,
                        col_archetypes,
                        count=1,
                        col_awake_slots=col_awake_slots,
                        overlay=overlay,
                        router=router,
                        pool=pool,
                        col_ahp_mask=col_ahp_mask,
                        protected_gids={pid},
                    )
                child_id = self._next_col_id
                self._next_col_id += 1
                c_phys = child_id
                if col_awake_slots is not None and overlay is not None:
                    p_slot = int(col_awake_slots[p_phys].item())
                    if p_slot >= 0:
                        overlay.consolidate_slot_to_nf4(
                            p_phys, p_slot, nf4_taps_u32, scales_fp16, preserve_high_byte=is_v2
                        )

            # D2 = Option A: keep intra-column recurrent weights AND per-area mean-pooled w_out_scale intact!
            nf4_taps_u32[c_phys].copy_(nf4_taps_u32[p_phys])
            if is_v2 and pool is not None and hasattr(pool, "scales_meta_fp16"):
                pool.scales_meta_fp16[c_phys].copy_(pool.scales_meta_fp16[p_phys])  # type: ignore[attr-defined]
            else:
                scales_fp16[c_phys].copy_(scales_fp16[p_phys])
            w_out_scale_fp16[c_phys] = w_out_scale_fp16[p_phys]
            psi_pool[c_phys].copy_(psi_pool[p_phys])
            col_area_ids[c_phys] = col_area_ids[p_phys]
            col_archetypes[c_phys] = col_archetypes[p_phys]
            if col_ahp_mask is not None:
                col_ahp_mask[c_phys] = 0

            detune = self.freq_break / math.sqrt(1.0 + max(0, parent.generation))
            lo, hi = self.omega_bounds
            if is_v2 and pool is not None and hasattr(pool, "decode_v2_omega") and hasattr(pool, "encode_v2_omega"):
                p_om = pool.decode_v2_omega(p_phys).clone()  # type: ignore[attr-defined]
                pool.encode_v2_omega(p_phys, torch.clamp(p_om * (1.0 - detune), min=lo, max=hi))  # type: ignore[attr-defined]
                pool.encode_v2_omega(c_phys, torch.clamp(p_om * (1.0 + detune), min=lo, max=hi))  # type: ignore[attr-defined]
            else:
                assert omega_pool is not None
                p_om = omega_pool[p_phys].clone()
                omega_pool[p_phys].copy_(torch.clamp(p_om * (1.0 - detune), min=lo, max=hi))
                omega_pool[c_phys].copy_(torch.clamp(p_om * (1.0 + detune), min=lo, max=hi))

            if router is not None:
                from mote.connectome_64 import CANONICAL_64_AREAS

                parent_area = int(col_area_ids[p_phys].item()) & 63
                parent_sub = router._col_subsystem.get(pid, CANONICAL_64_AREAS[parent_area].subsystem)
                if pkm_specializer is not None and hasattr(pkm_specializer, "on_mitotic_bud") and pid in getattr(pkm_specializer, "keys_126", {}):
                    pkm_specializer.on_mitotic_bud(pid, child_id, router, subsystem=parent_sub)
                else:
                    gen_k = torch.Generator().manual_seed(10_000 + child_id)
                    router.register_column(child_id, torch.randn(126, generator=gen_k), subsystem=parent_sub, vram_resident=True)
            if pool is not None and hasattr(pool, "acquire_awake_slot"):
                pool.acquire_awake_slot(c_phys, overlay=overlay)  # type: ignore[attr-defined]
            elif col_awake_slots is not None and overlay is not None:
                c_slot = -1
                if self._free_awake_slots:
                    c_slot = self._free_awake_slots.pop()
                elif c_phys < overlay.max_awake:
                    c_slot = c_phys
                if 0 <= c_slot < overlay.max_awake:
                    col_awake_slots[c_phys] = c_slot
                    overlay.delta_w_bf16[c_slot].zero_()
                    overlay.elig_bf16[c_slot].zero_()

            parent.generation += 1
            parent.age_ticks = 0
            parent.err_ema_fast *= 0.5
            parent.err_ema_slow *= 0.5
            self.records[child_id] = MoteLifecycleRecord(
                col_id=child_id,
                generation=parent.generation,
                age_ticks=0,
                last_routed_tick=self.tick,
                phi_ema=parent.phi_ema,
                is_awake=True,
                is_neonatal_core=False,
                sst_lateral_decorr=0.0,
            )
            if pager_obj is not None and hasattr(pager_obj, "mote_generation"):
                pager_obj.mote_generation[pid] = int(parent.generation)  # type: ignore[attr-defined]
                pager_obj.mote_generation[child_id] = int(parent.generation)  # type: ignore[attr-defined]
            self._awake_count += 1
            splits += 1
            self.splits_total += 1

        # Slow-timescale Wilting-Priesemann branching-ratio homeostat (subcritical 0.0 boosts gain!)
        sigma_est = estimate_branching_ratio_mr(torch.tensor(self._activity_hist))
        s_lo, s_hi = self.sigma_target
        if sigma_est < s_lo:
            self.exc_gain = min(2.0, self.exc_gain * 1.01)
        elif sigma_est > s_hi:
            self.exc_gain = max(0.25, self.exc_gain * 0.99)

        return GrowthTickReport(
            mitotic_splits=splits,
            hibernated_count=hibernated,
            awake_count=self.awake_count,
            quiescent_count=self.quiescent_count,
            total_motes=len(self.records),
            estimated_sigma=sigma_est,
            exc_gain=self.exc_gain,
        )

    def verify_nf4_split_shock(
        self,
        parent_nf4_u32: Tensor,
        parent_scales_fp16: Tensor,
    ) -> float:
        parent_w = unpack_mote_taps_nf4_u32(parent_nf4_u32, parent_scales_fp16)
        wa, wb, sa, sb = bud_nf4_zero_shock(parent_nf4_u32, parent_scales_fp16)
        sum_w = unpack_mote_taps_nf4_u32(wa, sa) + unpack_mote_taps_nf4_u32(wb, sb)
        return float((sum_w - parent_w).abs().max().item())

    def damped_activity_baseline(self, k_taps: int = 16) -> float:
        """Compute Euler-binomial tail-damped baseline (newest sample receives highest weight)."""
        if not self._activity_hist:
            return 0.0
        k = min(max(1, int(k_taps)), len(self._activity_hist))
        # Flip so index -1 (newest sample) receives the largest weight ~1.0 and oldest decays toward 0.
        w = euler_binomial_tail_weights(k, dtype=torch.float64).flip(0)
        tail = torch.tensor(self._activity_hist[-k:], dtype=torch.float64)
        return float((tail * w).sum().item() / w.sum().clamp_min(1e-12).item())


def okham_d2_scale_lock(sigma: float = 0.5) -> Dict[str, float]:
    """Unconditional OKHAM d=2 reflected angular-momentum scale-lock identity.

    For dyadic arms x_2 = 2^{-sigma}, y_2 = 2^{sigma - 1} (2*x_2*y_2 == 1):
    e_2 = x_2^2 + y_2^2, delta_2 = -ln(2)*(x_2^2 - y_2^2), and
    delta_2^2 == ln(2)^2 * (e_2^2 - 1), vanishing iff sigma == 0.5.
    """
    sig = float(sigma)
    ln2 = math.log(2.0)
    x2 = 2.0 ** (-sig)
    y2 = 2.0 ** (sig - 1.0)
    e2 = x2 * x2 + y2 * y2
    delta2 = -ln2 * (x2 * x2 - y2 * y2)
    identity_err = abs(delta2 * delta2 - (ln2 * ln2) * (e2 * e2 - 1.0))
    return {
        "sigma": sig,
        "x2": x2,
        "y2": y2,
        "e2": e2,
        "delta2": delta2,
        "identity_err": identity_err,
        "balanced": identity_err < 1e-12 and abs(delta2) < 1e-12,
    }


def okham_dual_band_homeostat(
    ff_arm: Tensor | float,
    fb_arm: Tensor | float,
    gain: float = 0.05,
    eps: float = 1e-12,
) -> Dict[str, float]:
    """Normalize empirical FF/FB wave arms to 2*x*y = 1 and return damping adjustment."""
    xf = float(ff_arm.detach().norm().item()) if isinstance(ff_arm, Tensor) else max(0.0, float(ff_arm))
    yb = float(fb_arm.detach().norm().item()) if isinstance(fb_arm, Tensor) else max(0.0, float(fb_arm))
    ln2 = math.log(2.0)
    prod = 2.0 * xf * yb
    if prod > float(eps):
        sc = 1.0 / math.sqrt(prod)
        xn, yn = xf * sc, yb * sc
        e2 = xn * xn + yn * yn
        delta2 = -ln2 * (xn * xn - yn * yn)
        id_err = abs(delta2 * delta2 - (ln2 * ln2) * (e2 * e2 - 1.0))
    else:
        e2 = 0.0
        delta2 = -ln2 * (xf * xf - yb * yb)
        id_err = 0.0
    # Pull FF down / FB up when delta2 < 0 (FF dominant), vice versa when delta2 > 0
    adj = max(-0.25, min(0.25, float(gain) * delta2))
    return {
        "e2": e2,
        "delta2": delta2,
        "identity_err": id_err,
        "ff_gain_mult": 1.0 + adj,
        "fb_gain_mult": 1.0 - adj,
    }


def euler_binomial_tail_weights(
    k_taps: int = 32,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Order-K Euler-binomial tail damping weights w_r = (sum_{ell=r+1..K} C(K, ell)) / 2^K."""
    k = max(1, int(k_taps))
    denom = float(2 ** k)
    vals = [sum(math.comb(k, ell) for ell in range(r + 1, k + 1)) / denom for r in range(k)]
    return torch.tensor(vals, dtype=dtype, device=device)


def euler_binomial_wave_damper(series: Tensor, k_taps: int = 32) -> Tensor:
    """Apply K-tap Euler-binomial tail smoothing along last dim for slow wave settling."""
    n = int(series.shape[-1])
    k = min(max(1, int(k_taps)), n)
    w_dtype = torch.float64 if series.dtype in (torch.float64, torch.complex128) else torch.float32
    w_tail = euler_binomial_tail_weights(k, dtype=w_dtype, device=series.device)
    if series.is_complex():
        w_tail = w_tail.to(dtype=series.dtype)
    if n <= k:
        return (series * w_tail).sum(dim=-1)
    return series[..., :-k].sum(dim=-1) + (series[..., -k:] * w_tail).sum(dim=-1)


# ---------------------------------------------------------------------------
# QCPF v2.0.0 Module 24: Pascal Lax Gray fusion & clamped lower-tri PL shear
# ---------------------------------------------------------------------------


def pascal_lax_gray_matrix(
    dim: int,
    *,
    inverse: bool = False,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Lower-triangular Pascal Lax Gray shear matrix `P[i,j]=C(i,j)` (or signed inverse)."""
    n = int(dim)
    if n <= 0:
        raise ValueError(f"dim must be positive, got {n}.")
    mat = torch.zeros((n, n), dtype=dtype, device=device)
    for i in range(n):
        for j in range(i + 1):
            val = float(math.comb(i, j))
            if inverse and ((i - j) & 1) == 1:
                val = -val
            mat[i, j] = val
    return mat


def pascal_lax_gray_fuse(z: Tensor, *, block_size: int = 16) -> Tensor:
    """Apply causal Pascal Lax Gray fusion `y = P z` along the last dimension.

    Uses exact `int64` arithmetic for integer inputs and `float64` block-lower-triangular
    causal Pascal blocks (default `block_size=16`) for floating-point inputs so large
    dimensions (`dim > 32`) stay numerically exact (`err < 1e-9`) while preserving strict
    `n -> m` neurogenesis stabilization and stream-order sensitivity.
    """
    if z.dim() == 0 or int(z.shape[-1]) <= 0:
        raise ValueError(f"Expected non-empty >= 1D tensor, got shape {tuple(z.shape)}.")
    n = int(z.shape[-1])
    bs = max(1, int(block_size))
    is_int = not z.is_floating_point() and not z.is_complex()
    work_dt = torch.int64 if is_int else torch.float64
    zw = z.to(work_dt)
    if n <= bs:
        p = pascal_lax_gray_matrix(n, inverse=False, dtype=work_dt, device=z.device)
        return zw @ p.T
    out_chunks: List[Tensor] = []
    for off in range(0, n, bs):
        cur = min(bs, n - off)
        p = pascal_lax_gray_matrix(cur, inverse=False, dtype=work_dt, device=z.device)
        out_chunks.append(zw[..., off : off + cur] @ p.T)
    return torch.cat(out_chunks, dim=-1)


def pascal_lax_gray_unfuse(y: Tensor, *, block_size: int = 16) -> Tensor:
    """Exact two-sided signed binomial inverse `z = P^{-1} y` along the last dimension."""
    if y.dim() == 0 or int(y.shape[-1]) <= 0:
        raise ValueError(f"Expected non-empty >= 1D tensor, got shape {tuple(y.shape)}.")
    n = int(y.shape[-1])
    bs = max(1, int(block_size))
    is_int = not y.is_floating_point() and not y.is_complex()
    work_dt = torch.int64 if is_int else torch.float64
    yw = y.to(work_dt)
    if n <= bs:
        pinv = pascal_lax_gray_matrix(n, inverse=True, dtype=work_dt, device=y.device)
        return yw @ pinv.T
    out_chunks: List[Tensor] = []
    for off in range(0, n, bs):
        cur = min(bs, n - off)
        pinv = pascal_lax_gray_matrix(cur, inverse=True, dtype=work_dt, device=y.device)
        out_chunks.append(yw[..., off : off + cur] @ pinv.T)
    return torch.cat(out_chunks, dim=-1)


def clamped_pl_lower_triangular_shear(
    x: Tensor,
    shear_tril: Tensor,
    *,
    collar_r: float = 2.0,
) -> Tensor:
    """Division-free clamped lower-triangular PL shear bijection (far-field collar `[-r, r]`).

    Matches `Mote.HypergridPascalGrayAndAnchoring.plShear3`:
      `y_i = x_i + sum_{j < i} S_{ij} * clamp(y_j, -r, r)`.
    """
    r = float(collar_r)
    if not math.isfinite(r) or r < 0.0:
        raise ValueError(f"collar_r must be finite and non-negative, got {collar_r}.")
    if x.dim() == 0 or int(x.shape[-1]) <= 0:
        raise ValueError(f"Expected non-empty >= 1D tensor, got shape {tuple(x.shape)}.")
    n = int(x.shape[-1])
    if tuple(shear_tril.shape) != (n, n):
        raise ValueError(f"Expected shear_tril shape ({n}, {n}), got {tuple(shear_tril.shape)}.")
    xf = x.float() if x.dtype not in (torch.float32, torch.float64) else x
    st = shear_tril.to(dtype=xf.dtype, device=xf.device)
    y_cols: List[Tensor] = []
    for i in range(n):
        yi = xf[..., i]
        for j in range(i):
            yi = yi + st[i, j] * y_cols[j].clamp(-r, r)
        y_cols.append(yi)
    return torch.stack(y_cols, dim=-1)


def clamped_pl_lower_triangular_unshear(
    y: Tensor,
    shear_tril: Tensor,
    *,
    collar_r: float = 2.0,
) -> Tensor:
    """Exact two-sided inverse of `clamped_pl_lower_triangular_shear` (zero division)."""
    r = float(collar_r)
    if not math.isfinite(r) or r < 0.0:
        raise ValueError(f"collar_r must be finite and non-negative, got {collar_r}.")
    if y.dim() == 0 or int(y.shape[-1]) <= 0:
        raise ValueError(f"Expected non-empty >= 1D tensor, got shape {tuple(y.shape)}.")
    n = int(y.shape[-1])
    if tuple(shear_tril.shape) != (n, n):
        raise ValueError(f"Expected shear_tril shape ({n}, {n}), got {tuple(shear_tril.shape)}.")
    yf = y.float() if y.dtype not in (torch.float32, torch.float64) else y
    st = shear_tril.to(dtype=yf.dtype, device=yf.device)
    x_cols: List[Tensor] = []
    for i in range(n):
        xi = yf[..., i]
        for j in reversed(range(i)):
            xi = xi - st[i, j] * yf[..., j].clamp(-r, r)
        x_cols.append(xi)
    return torch.stack(x_cols, dim=-1)


# ---------------------------------------------------------------------------
# QCPF v2.2.0 Module 27: 4D Combinator Tesseract & Finite S-Algebra Arbor Gate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FiniteSAlgebraCertificate:
    """Module 27 classification & finite S-algebra soundness certificate for arbor seeds.

    Clean-room formalization matching `Mote.BiphasicCombinatorTesseractAnd3DLaminarVorticity`:
    maps combinator basis flags `(has_I, has_B, has_C, has_K)` onto the 16-vertex 4D tesseract
    (`W=0` non-erasing `{S,B,C,I}` cube vs. `W=1` `+K` Phase-II collapse) and classifies
    minimal pure-`S` dendritic/axon/spiral morphologies in `O(|t|)`.
    """

    vertex_bits: int
    has_i: bool
    has_b: bool
    has_c: bool
    has_k: bool
    erasing_collapse: bool
    reversible_branching_capable: bool
    morphology: str
    term_size: int
    s_algebra_sound: bool
    s_algebra_value: int = 0


def _ast_parse_cterm(node: object) -> object:
    """Parse nested tuple/list application AST (folding flat tuples left-associatively)."""
    if isinstance(node, (tuple, list)):
        if len(node) == 0:
            raise ValueError("term_tokens must contain at least one symbol.")
        acc = _ast_parse_cterm(node[0])
        for item in node[1:]:
            acc = ("APP", acc, _ast_parse_cterm(item))
        return acc
    tok = str(node).strip()
    if not tok:
        raise ValueError("term_tokens must not contain empty symbols.")
    return tok


def _ast_collect_leaves(ast: object, out: List[str]) -> None:
    if isinstance(ast, tuple) and len(ast) == 3 and ast[0] == "APP":
        _ast_collect_leaves(ast[1], out)
        _ast_collect_leaves(ast[2], out)
    else:
        out.append(str(ast))


def _ast_has_leaf(ast: object, target: str) -> bool:
    if isinstance(ast, tuple) and len(ast) == 3 and ast[0] == "APP":
        return _ast_has_leaf(ast[1], target) or _ast_has_leaf(ast[2], target)
    return str(ast) == target


def _ast_eval_s_alg(ast: object) -> int:
    """O(|t|) recursive evaluation on the Fin 2 idempotent semilattice S-algebra (op = |, sVal = 0, T = 1)."""
    if isinstance(ast, tuple) and len(ast) == 3 and ast[0] == "APP":
        return _ast_eval_s_alg(ast[1]) | _ast_eval_s_alg(ast[2])
    return 1 if str(ast) == "T" else 0


def _ast_spine(ast: object) -> Tuple[str, List[object]]:
    args: List[object] = []
    cur = ast
    while isinstance(cur, tuple) and len(cur) == 3 and cur[0] == "APP":
        args.append(cur[2])
        cur = cur[1]
    args.reverse()
    return str(cur), args


def certify_productive_arbor_seed(
    *,
    has_i: bool = True,
    has_b: bool = True,
    has_c: bool = True,
    has_k: bool = False,
    term_tokens: Tuple[object, ...] | List[object] = ("S", "T", "T"),
) -> FiniteSAlgebraCertificate:
    """Classify a combinator arbor seed AST on the 16-vertex tesseract and verify `S`-algebra soundness."""
    bi, bb, bc, bk = bool(has_i), bool(has_b), bool(has_c), bool(has_k)
    vbits = (1 if bi else 0) | (2 if bb else 0) | (4 if bc else 0) | (8 if bk else 0)
    # Non-erasing reversible branching requires +C (breaks M3 right-projection wall) and W=0 (no +K).
    reversible_branching = (not bk) and bc and bb and bi

    if not term_tokens:
        raise ValueError("term_tokens must contain at least one symbol.")
    ast = _ast_parse_cterm(term_tokens)
    leaves: List[str] = []
    _ast_collect_leaves(ast, leaves)

    allowed_base = {"S", "T", "n", "m"}
    if bi:
        allowed_base.add("I")
    if bb:
        allowed_base.add("B")
    if bc:
        allowed_base.add("C")
    if bk:
        allowed_base.add("K")
    sound = all(tok in allowed_base for tok in leaves)
    s_val = _ast_eval_s_alg(ast) if sound else 0

    head, args = _ast_spine(ast)
    if bk:
        morphology = "collapsed_pruned"
    elif head == "S" and len(args) == 2:
        if _ast_has_leaf(args[0], "T") and _ast_has_leaf(args[1], "T"):
            morphology = "dendritic"
        elif _ast_has_leaf(args[0], "T") and (_ast_has_leaf(args[1], "n") or _ast_has_leaf(args[1], "m")):
            morphology = "axon"
        elif _ast_has_leaf(args[0], "T") or _ast_has_leaf(args[1], "T"):
            morphology = "spiral"
        else:
            morphology = "non_productive"
    elif head == "S" and len(args) <= 1:
        if len(args) == 0 or _ast_has_leaf(args[0], "T"):
            morphology = "spiral"
        else:
            morphology = "non_productive"
    else:
        morphology = "non_productive"

    return FiniteSAlgebraCertificate(
        vertex_bits=vbits,
        has_i=bi,
        has_b=bb,
        has_c=bc,
        has_k=bk,
        erasing_collapse=bk,
        reversible_branching_capable=reversible_branching,
        morphology=morphology,
        term_size=len(leaves),
        s_algebra_sound=sound,
        s_algebra_value=s_val,
    )
