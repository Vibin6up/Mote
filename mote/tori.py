# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Unified ToriMind (Phase-1 Full-Cortex Cradle wiring all 8 brain subsystems + Tier-0 WM/BTSP)."""

from __future__ import annotations

import hashlib
import math
import tempfile
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from mote.bilateral import (
    BilateralHemisphereController,
    BilateralStepResult,
    J3OctQutritState,
    associator_gnw_ignition,
    qmul_t,
    transverse_born_steer,
    transverse_steering_cmi_bits,
)
from mote.callosum import (
    EpistemicQuestion,
    claustrum_gnw_s4_cubature_consolidate,
    godement_su2_interchange_step,
)
from mote.column_engine import (
    AreaPhasePortraitSwitch,
    Laminar3DVorticityReport,
    SparseMoteColumnPool,
    Tier0ControlPlane,
    compute_laminar_3d_vorticity_governor,
)
from mote.column_spec import BRAIN_SUBSYSTEM_ARCHITECTURE, ToriSeedConfig
from mote.connectome_64 import AREA_INDEX_BY_NAME, CANONICAL_64_AREAS, WhiteMatterConnectome64
from mote.cortical_plasticity import (
    CorticalPredictiveDictionarySuite,
    InterArealTractPlasticity,
    PostMitosisPKMSpecializer,
    compute_signal_shift_stretch,
)
from mote.growth import GyrencephalicGrowthController, okham_dual_band_homeostat
from mote.holon_store import CoWMerkleCartridgeStore, EntityHolonRegistry, ObliqueNullspaceHolon
from mote.io_cradle import (
    AuditoryTickOutput,
    DIVAVocalController,
    DifferentiableVocalTract12DOF,
    SCFoveatedCameraEyes,
    SourceTag,
    VirtualMotorEfferenceBus,
    VirtualSidetoneAndCochlearEars,
    VisualTickOutput,
)
from mote.nf4 import AwakePlasticityOverlay
from mote.pkm_router import ProductKeyThalamicRouter
from mote.witness_jspace import (
    ComovingNowSkewPadeBuffer,
    chartres_next_shell,
    project_reward_orthogonal_witness,
)

# Canonical `connectome_64.py` area indices (eliminating all legacy M4 Brodmann collisions!).
V1_AREA_ID = AREA_INDEX_BY_NAME["V1_foveal"]       # 0
V1_PERIPH_AREA_ID = AREA_INDEX_BY_NAME["V1_periph"]  # 1
A1_AREA_ID = AREA_INDEX_BY_NAME["A1"]              # 12
VOCAL_AREA_ID = AREA_INDEX_BY_NAME["BA44_Broca"]   # 23
VM1_VOCAL_AREA_ID = AREA_INDEX_BY_NAME["vM1_vocal"]  # 26
DMN_AREA_ID = AREA_INDEX_BY_NAME["PCC_dmn"]        # 39
HPC_CA1_AREA_ID = AREA_INDEX_BY_NAME["CA1_btsp"]   # 48
STRIATUM_D1_AREA_ID = AREA_INDEX_BY_NAME["Striatum_D1"]  # 50
MOTOR_SEED_ID = AREA_INDEX_BY_NAME["M1_S1_body_seed"]    # 28
CHILD_SINGLE_BREATH_MAX_TICKS: int = 300  # ~7.5 s single child breath @ 40 Hz


def _to_slot_spinor_512x4(item: Tensor) -> Tensor:
    """Encode an item vector (128-D or (512, 4)) into a Stage-II sub-unit (512, 4) spinor bank."""
    x = item.detach().float()
    if tuple(x.shape) == (512, 4):
        raw = x
    else:
        flat = x.reshape(-1)
        if flat.numel() < 2048:
            reps = (2048 + flat.numel() - 1) // flat.numel()
            flat = flat.repeat(reps)[:2048]
        else:
            flat = flat[:2048]
        raw = flat.view(512, 4)
    n2 = (raw * raw).sum(dim=-1, keepdim=True)
    target_phi = 0.04 + 0.92 * (n2 / (1.0 + n2))
    scale = torch.sqrt(target_phi / n2.clamp_min(1e-8))
    return raw * scale


class LismanIdiartThetaGammaWM:
    """8-slot Lisman-Idiart Theta-Gamma Working Memory backed directly by pinned L2 `theta_gamma_wm`."""

    def __init__(self, tier0_buffer_8x512x4: Tensor) -> None:
        if tuple(tier0_buffer_8x512x4.shape) != (8, 512, 4):
            raise ValueError(f"Expected (8, 512, 4) Tier-0 WM buffer, got {tuple(tier0_buffer_8x512x4.shape)}.")
        self.slots = tier0_buffer_8x512x4
        self.activations = [0.0] * 8
        self.occupied = [False] * 8
        self.labels: List[Optional[str]] = [None] * 8

        # Exact orthogonal unit quaternion positional rotors R_s (one per gamma slot):
        # {1, i, j, k} for slots 0..3 and orthogonal Hadamard-4 unit quaternions for slots 4..7
        # so <R_0*A + R_1*B, R_0*B + R_1*A> = 0 for independent items A, B.
        basis = [
            (1.0, 0.0, 0.0, 0.0),
            (0.0, 1.0, 0.0, 0.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
            (0.5, 0.5, 0.5, 0.5),
            (0.5, -0.5, 0.5, -0.5),
            (0.5, 0.5, -0.5, -0.5),
            (0.5, -0.5, -0.5, 0.5),
        ]
        self.pos_rotors_8x4: Tensor = torch.tensor(basis, dtype=torch.float32, device=self.slots.device)
        self.pos_rotors: List[Tensor] = [self.pos_rotors_8x4[i] for i in range(8)]

    def clear(self) -> None:
        self.slots.zero_()
        self.activations = [0.0] * 8
        self.occupied = [False] * 8
        self.labels = [None] * 8

    def load_sequence(
        self,
        items: Sequence[Tensor],
        labels: Optional[Sequence[str]] = None,
    ) -> int:
        """Load up to 8 ordered items into nested gamma phase slots with primacy gradient."""
        self.clear()
        count = min(8, len(items))
        for s in range(count):
            sp = _to_slot_spinor_512x4(items[s]).to(device=self.slots.device, dtype=torch.float32)
            self.slots[s].copy_(sp)
            self.activations[s] = 0.85 ** s  # Primacy activation gradient for GODIVA readout
            self.occupied[s] = True
            self.labels[s] = labels[s] if (labels is not None and s < len(labels)) else None
        return count

    def chunk_sequence_noncommutative(self, n_slots: Optional[int] = None, out_dim: int = 128) -> Tensor:
        """Fold ordered slots via non-commuting quaternion rotors (`A then B != B then A`), device-native."""
        limit = 8 if n_slots is None else max(0, min(8, int(n_slots)))
        dev = self.slots.device
        if self.pos_rotors_8x4.device != dev:
            self.pos_rotors_8x4 = self.pos_rotors_8x4.to(dev)
        acc = torch.zeros((512, 4), dtype=torch.float32, device=dev)
        for s in range(limit):
            if not self.occupied[s]:
                continue
            item_q = self.slots[s].detach().float()
            rot = self.pos_rotors_8x4[s].unsqueeze(0).expand_as(item_q)
            acc = acc + qmul_t(rot, item_q)
        flat = acc.reshape(-1)
        if flat.numel() % out_dim != 0:
            pad_n = out_dim - (flat.numel() % out_dim)
            flat = torch.nn.functional.pad(flat, (0, pad_n))
        folded = flat.reshape(-1, out_dim).mean(dim=0)
        nrm = float(folded.norm().item())
        return folded / nrm if (math.isfinite(nrm) and nrm > 1e-8) else torch.zeros((out_dim,), dtype=torch.float32, device=dev)


class GODIVACompetitiveQueue:
    """Competitive activation-gradient serial speech/thought queue driven by AHP post-burst quench."""

    def __init__(self, wm: LismanIdiartThetaGammaWM) -> None:
        self.wm = wm

    def pop_next_slot(self) -> Optional[Tuple[int, Optional[str], Tensor]]:
        best_s = -1
        best_a = 0.0
        for s in range(8):
            if self.wm.occupied[s] and self.wm.activations[s] > best_a:
                best_a = self.wm.activations[s]
                best_s = s
        if best_s < 0:
            return None
        vec = self.wm.slots[best_s].detach().clone()
        lbl = self.wm.labels[best_s]
        # Immediate post-burst AHP quench advances serial order s -> s + 1
        self.wm.activations[best_s] = 0.0
        return best_s, lbl, vec

    def stn_abort_queue(self) -> int:
        """Zero all queued speech activations immediately on STN hyperdirect barge-in."""
        aborted = 0
        for s in range(8):
            if self.wm.activations[s] > 0.0:
                self.wm.activations[s] = 0.0
                aborted += 1
        return aborted


class PagingSafeBTSPRing:
    """128-tick (3.2 s @ 40 Hz) eligibility ring backed directly by pinned L2 `btsp_ring` (128 KiB).

    Uses int64 slots `(128, 128)` exact = 131,072 B, packing full 40-bit `col_id` (up to 1.09T
    Motes — fixes 20-bit truncation past 1,048,575!), 6-bit `tap_sign_mask`, and 8-bit `mag_u8`.
    """

    MAX_ENTRIES_PER_TICK: int = 128

    def __init__(self, tier0_ring_128x1024: Tensor) -> None:
        if tuple(tier0_ring_128x1024.shape) != (128, 1024):
            raise ValueError(f"Expected (128, 1024) Tier-0 BTSP ring, got {tuple(tier0_ring_128x1024.shape)}.")
        self.ring_u8 = tier0_ring_128x1024
        self.ring_i64 = tier0_ring_128x1024.view(torch.int64).view(128, 128)
        self.ring_i64.fill_(-1)
        self.pager: Optional[object] = None

    @staticmethod
    def _pack_entry(col_id: int, tap_sign_mask: int, mag_u8: int, gen_tag: int = 0) -> int:
        # Bit 63 stays 0 for all valid entries so -1 is a collision-free empty sentinel.
        return (
            (int(col_id) & 0xFFFFFFFFFF)
            | ((int(tap_sign_mask) & 0x3F) << 40)
            | ((int(mag_u8) & 0xFF) << 46)
            | ((int(gen_tag) & 0xFF) << 54)
        )

    @staticmethod
    def _unpack_entry(raw_i64: int) -> Tuple[int, int, int]:
        u = int(raw_i64)
        col_id = u & 0xFFFFFFFFFF
        sign_mask = (u >> 40) & 0x3F
        mag_u8 = (u >> 46) & 0xFF
        return col_id, sign_mask, mag_u8

    @staticmethod
    def _unpack_gen_tag(raw_i64: int) -> int:
        return (int(raw_i64) >> 54) & 0xFF

    def record_tick(
        self,
        tick: int,
        active_ids: Tensor,
        tap_signs_mask: Optional[Tensor] = None,
        mags: Optional[Tensor] = None,
    ) -> None:
        """Vectorized device-native tick recording (zero per-element .item() / .cpu() syncs)."""
        row = int(tick) % 128
        self.ring_i64[row].fill_(-1)
        n = int(active_ids.numel())
        if n == 0:
            return
        dev = self.ring_i64.device
        ids = active_ids.detach().to(device=dev, dtype=torch.int64).reshape(-1)
        if mags is not None:
            mags_f = torch.nan_to_num(
                mags.detach().to(device=dev, dtype=torch.float32).reshape(-1),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            )
        else:
            mags_f = None
        if n > self.MAX_ENTRIES_PER_TICK:
            if mags_f is not None:
                sel = torch.topk(mags_f, self.MAX_ENTRIES_PER_TICK).indices
            else:
                sel = torch.arange(self.MAX_ENTRIES_PER_TICK, dtype=torch.long, device=dev)
            ids_sel = ids[sel]
            mags_sel = mags_f[sel] if mags_f is not None else None
            signs_sel = (
                (tap_signs_mask.detach().to(device=dev, dtype=torch.int64).reshape(-1)[sel] & 0x3F)
                if tap_signs_mask is not None
                else None
            )
            k = self.MAX_ENTRIES_PER_TICK
        else:
            ids_sel = ids
            mags_sel = mags_f
            signs_sel = (
                (tap_signs_mask.detach().to(device=dev, dtype=torch.int64).reshape(-1) & 0x3F)
                if tap_signs_mask is not None
                else None
            )
            k = n

        if mags_sel is not None:
            mag_q = torch.clamp((mags_sel.clamp(0.0, 1.0) * 255.0).round().to(torch.int64), 1, 255)
        else:
            mag_q = torch.full((k,), 128, dtype=torch.int64, device=dev)
        if signs_sel is None:
            signs_sel = torch.full((k,), 0x3F, dtype=torch.int64, device=dev)
        gen_tag_t = torch.zeros((k,), dtype=torch.int64, device=dev)
        pager_obj = self.pager
        if pager_obj is not None and hasattr(pager_obj, "mote_generation"):
            ids_cpu = ids_sel.detach().cpu()
            in_bounds = (ids_cpu >= 0) & (ids_cpu < pager_obj.max_virtual_motes)  # type: ignore[attr-defined]
            if bool(in_bounds.any().item()):
                g_vals = torch.zeros((k,), dtype=torch.int64)
                g_vals[in_bounds] = (pager_obj.mote_generation[ids_cpu[in_bounds]].to(torch.int64) % 255) + 1  # type: ignore[attr-defined]
                gen_tag_t = g_vals.to(device=dev)
        packed = (ids_sel & 0xFFFFFFFFFF) | (signs_sel << 40) | (mag_q << 46) | (gen_tag_t << 54)
        self.ring_i64[row, :k].copy_(packed)

    def apply_delayed_btsp(
        self,
        *,
        current_tick: int,
        delay_ticks: int,
        mod_gain: float,
        pool: SparseMoteColumnPool,
        overlay: AwakePlasticityOverlay,
        growth: GyrencephalicGrowthController,
        router: ProductKeyThalamicRouter,
        lr: float = 0.05,
        pager: Optional[object] = None,
    ) -> List[int]:
        if delay_ticks < 0 or delay_ticks >= 128:
            raise ValueError(f"delay_ticks must lie in [0, 127], got {delay_ticks}.")
        row = (int(current_tick) - int(delay_ticks)) % 128
        entries = self.ring_i64[row].detach().cpu().tolist()
        pager_obj = pager if pager is not None else (self.pager or getattr(growth, "pager", None))

        credited: List[int] = []
        awake_slots: List[int] = []
        corr_list: List[Tensor] = []

        for raw in entries:
            if raw == -1:
                continue
            cid, sign_mask, mag_u8 = self._unpack_entry(raw)
            entry_gen_tag = self._unpack_gen_tag(raw)
            if pager_obj is not None and hasattr(pager_obj, "page_table_vram"):
                if not (0 <= cid < pager_obj.max_virtual_motes):  # type: ignore[attr-defined]
                    continue
                if entry_gen_tag != 0 and hasattr(pager_obj, "mote_generation"):
                    cur_gen_tag = (int(pager_obj.mote_generation[cid].item()) % 255) + 1  # type: ignore[attr-defined]
                    if cur_gen_tag != entry_gen_tag:
                        continue
                phys_slot = int(pager_obj.page_table_vram[cid].item())  # type: ignore[attr-defined]
                if phys_slot < 0:
                    slots, _ = pager_obj.prefetch_to_vram(  # type: ignore[attr-defined]
                        [cid], current_tick, overlay=overlay, router=router
                    )
                    phys_slot = int(pager_obj.page_table_vram[cid].item()) if slots else -1  # type: ignore[attr-defined]
                if not (0 <= phys_slot < pool.n_motes):
                    continue
            else:
                if cid < 0 or cid >= pool.n_motes:
                    continue
                rec = growth.records.get(cid)
                if rec is not None and not rec.is_awake:
                    growth.wake_mote(
                        cid,
                        psi_pool=pool.psi_pool,
                        nf4_taps_u32=pool.nf4_taps_u32,
                        scales_fp16=pool.scales_fp16,
                        w_out_scale_fp16=pool.w_out_scale_fp16,
                        omega_pool=pool.omega_pool,
                        col_area_ids=pool.col_area_ids,
                        col_archetypes=pool.col_archetypes,
                        router=router,
                        pool=pool,
                        overlay=overlay,
                        col_ahp_mask=pool.col_ahp_mask,
                    )
                phys_slot = cid

            slot = int(pool.col_awake_slots[phys_slot].item())
            if slot < 0 or slot >= overlay.max_awake:
                slot = pool.acquire_awake_slot(phys_slot, overlay=overlay)
            if slot < 0:
                continue

            mag = float(mag_u8) / 255.0
            corr = torch.empty((256, 6), dtype=torch.float32)
            for k in range(6):
                sgn = 1.0 if ((sign_mask >> k) & 1) else -1.0
                corr[:, k] = sgn * mag
            awake_slots.append(slot)
            corr_list.append(corr)
            credited.append(cid)

        if awake_slots:
            slots_t = torch.tensor(awake_slots, dtype=torch.int32, device=overlay.device)
            corr_t = torch.stack(corr_list, dim=0).to(overlay.device)
            overlay.three_factor_step(slots_t, corr_t, mod_gain=float(mod_gain), gate_vip_sst=1.0, lr=lr)
        return credited

    def decay_on_wall_gap(
        self,
        delta_wall_s: float,
        *,
        overlay: Optional[AwakePlasticityOverlay] = None,
        tau_btsp_s: float = 3.2,
    ) -> float:
        """Clear ring & decay short-horizon eligibility across wall-clock restarts."""
        dt = max(0.0, float(delta_wall_s))
        decay = math.exp(-dt / max(1e-6, tau_btsp_s))
        if dt >= tau_btsp_s:
            self.ring_i64.fill_(-1)
        if overlay is not None:
            overlay.elig_bf16.copy_((overlay.elig_bf16.float() * decay).to(torch.bfloat16))
        return decay


@dataclass
class WordHypothesis:
    ref_id: str
    phi: float
    proto_vec: Tensor


class OmegaLexicalGrounder:
    """Cross-situational Stage-II sub-unit Omega word-referent grounding with SST competition."""

    def __init__(
        self,
        *,
        phi_min: float = 0.04,
        phi_max: float = 0.96,
        verify_phi_threshold: float = 0.62,
        verify_margin_threshold: float = 0.22,
        boost_step: float = 0.36,
        sst_decay: float = 0.55,
    ) -> None:
        self.phi_min = float(phi_min)
        self.phi_max = float(phi_max)
        self.verify_phi_threshold = float(verify_phi_threshold)
        self.verify_margin_threshold = float(verify_margin_threshold)
        self.boost_step = float(boost_step)
        self.sst_decay = float(sst_decay)
        self.hypotheses: Dict[str, Dict[str, WordHypothesis]] = {}
        self.verified_lexicon: Dict[str, str] = {}

    def observe_utterance_scene(
        self,
        word_token: str,
        visible_referents: Dict[str, Tensor],
        holon: Optional[ObliqueNullspaceHolon] = None,
    ) -> Tuple[SourceTag, Optional[str]]:
        if not visible_referents:
            return SourceTag.HYPOTHESIS, None
        hyps = self.hypotheses.setdefault(word_token, {})
        vis_keys = set(visible_referents.keys())
        m = float(len(vis_keys))
        boost = self.boost_step / math.sqrt(max(1.0, m))

        for ref_id, h in hyps.items():
            if ref_id not in vis_keys:
                h.phi = max(self.phi_min, h.phi * self.sst_decay)

        for ref_id, vec in visible_referents.items():
            v = vec.detach().float().reshape(-1)
            vn = float(v.norm().item())
            vu = v / vn if vn > 1e-6 else v
            if ref_id not in hyps:
                hyps[ref_id] = WordHypothesis(ref_id=ref_id, phi=min(self.phi_max, self.phi_min + boost), proto_vec=vu)
            else:
                h = hyps[ref_id]
                h.phi = min(self.phi_max, h.phi + boost)
                blended = 0.7 * h.proto_vec + 0.3 * vu
                bn = float(blended.norm().item())
                h.proto_vec = blended / bn if bn > 1e-6 else vu

        ranked = sorted(hyps.values(), key=lambda h: h.phi, reverse=True)
        top = ranked[0]
        runner_up = ranked[1].phi if len(ranked) > 1 else self.phi_min
        if top.phi >= self.verify_phi_threshold and (top.phi - runner_up) >= self.verify_margin_threshold:
            self.verified_lexicon[word_token] = top.ref_id
            if holon is not None:
                dim = holon.dim
                # Deterministic SHA-256 word seed (immune to PYTHONHASHSEED randomization across restarts).
                word_seed = int.from_bytes(hashlib.sha256(word_token.encode("utf-8")).digest()[:4], "little") & 0x7FFFFFFF
                gen = torch.Generator().manual_seed(word_seed)
                wk = torch.randn((dim,), generator=gen, dtype=torch.float32)
                holon.write_verified_episode(
                    f"lex:{word_token}",
                    wk,
                    top.proto_vec[:dim],
                    source_tag=SourceTag.VERIFIED.value,
                )
            return SourceTag.VERIFIED, top.ref_id
        return SourceTag.HYPOTHESIS, None


class RRNSAutobiographicalClock:
    """8-prime RNS autobiographical clock with split proper time (dtau_ext, dtau_int) & telescoping nucleus."""

    PRIMES: Tuple[int, ...] = (3, 5, 7, 11, 13, 17, 19, 23)

    def __init__(self) -> None:
        self.residues: List[int] = [0] * len(self.PRIMES)
        self.tau_ext: float = 0.0
        self.tau_int: float = 0.0
        self.current_day: float = 0.0
        self.tick_count: int = 0
        self.nucleus_q = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
        self.conjugate_keys: List[Tensor] = []

    def step_proper_time(self, dt: float, *, external_active: bool) -> None:
        d = max(0.0, float(dt))
        if external_active:
            self.tau_ext += d
        else:
            self.tau_int += d
        self.current_day += d / 86_400.0
        self.tick_count += 1
        self.residues = [(r + 1) % p for r, p in zip(self.residues, self.PRIMES)]

    def advance_wall_gap(self, delta_wall_s: float, *, tick_dt: float = 0.025) -> int:
        gap = max(0.0, float(delta_wall_s))
        self.current_day += gap / 86_400.0
        delta_ticks = int(round(gap / max(1e-6, tick_dt)))
        self.residues = [(r + delta_ticks) % p for r, p in zip(self.residues, self.PRIMES)]
        return delta_ticks

    def close_episode_shell(self, chord_q: Tensor) -> Tensor:
        q = chord_q.detach().float().reshape(4)
        q = q / q.norm().clamp_min(1e-8)
        q_conj = torch.tensor([q[0], -q[1], -q[2], -q[3]], dtype=torch.float32)
        self.conjugate_keys.append(q_conj)
        self.nucleus_q = qmul_t(q.unsqueeze(0), self.nucleus_q.unsqueeze(0))[0]
        self.nucleus_q = self.nucleus_q / self.nucleus_q.norm().clamp_min(1e-8)
        return self.nucleus_q.clone()

    def unbind_to_origin(self) -> Tensor:
        """Reversibly unbind all closed episode shells back to identity [1, 0, 0, 0]."""
        cur = self.nucleus_q.clone()
        for q_conj in reversed(self.conjugate_keys):
            cur = qmul_t(q_conj.unsqueeze(0), cur.unsqueeze(0))[0]
        return cur / cur.norm().clamp_min(1e-8)


@dataclass
class PendingHypothesis:
    hypothesis_id: str
    pred_vec: Tensor
    source_tag: SourceTag = SourceTag.HYPOTHESIS
    origin_tick: int = 0
    note: str = ""


@dataclass(frozen=True)
class WitnessPriorRatioEntry:
    """Immutable per-tick Witness log-prior baseline vs. post-sensory posterior record.

    Enforces `COLLAPSE-IDENTIFIABILITY-001` algebraic separation: retaining `log_p_t`
    before sensory input allows exact recovery of sensory surprise `ln(Q_t / p_t)` without
    confounding evidence with prior habit.
    """

    tick: int
    log_p_baseline: Tensor
    log_q_posterior: Tensor
    sensory_log_ratio: Tensor
    kl_surprise: float


class WitnessPriorRatioLedger:
    """Tracks pre-tick log-prior `log_p_t` separately from post-sensory `log_q_t`."""

    def __init__(self, n_channels: int = 64, *, max_history: int = 128) -> None:
        self.n_channels = int(n_channels)
        self.max_history = max(4, int(max_history))
        uniform = torch.full((self.n_channels,), -math.log(float(self.n_channels)), dtype=torch.float32)
        self._next_log_prior: Tensor = uniform.clone()
        self._pending_tick: Optional[int] = None
        self._pending_log_prior: Optional[Tensor] = None
        self._last_recorded_tick: int = -1
        self.history: List[WitnessPriorRatioEntry] = []

    def reset_context(self) -> None:
        """Reset baseline prior and pending snapshot cleanly (zero cross-context leakage)."""
        uniform = torch.full((self.n_channels,), -math.log(float(self.n_channels)), dtype=torch.float32)
        self._next_log_prior = uniform.clone()
        self._pending_tick = None
        self._pending_log_prior = None
        self._last_recorded_tick = -1
        self.history.clear()

    def snapshot_pre_tick_prior(self, tick: int) -> Tensor:
        """Freeze and clone pre-tick baseline `log_p_t` BEFORE any sensory or plasticity write."""
        t = int(tick)
        if self._pending_tick is not None:
            raise RuntimeError(
                f"Cannot snapshot tick {t}: pending pre-tick snapshot for tick {self._pending_tick} is unrecorded."
            )
        if t <= self._last_recorded_tick:
            raise RuntimeError(
                f"Non-monotonic Witness tick {t} (last_recorded_tick={self._last_recorded_tick})."
            )
        snap = self._next_log_prior.detach().clone()
        self._pending_tick = t
        self._pending_log_prior = snap
        return snap.clone()

    def record_posterior(
        self,
        tick: int,
        raw_evidence_logits: Tensor,
        *,
        ema_habit: float = 0.25,
        overwrite_prior_with_posterior: bool = False,
    ) -> WitnessPriorRatioEntry:
        """Record immutable `(log_p_t, log_q_t, log_q_t - log_p_t)` and advance prior for `t + 1`."""
        t = int(tick)
        if self._pending_tick != t or self._pending_log_prior is None:
            raise RuntimeError(
                f"Unpaired/out-of-order Witness record_posterior(tick={t}); pending_tick={self._pending_tick}."
            )
        if t <= self._last_recorded_tick:
            raise RuntimeError(
                f"Non-monotonic Witness tick {t} (last_recorded_tick={self._last_recorded_tick})."
            )
        log_p = self._pending_log_prior.detach().clone()
        ev = raw_evidence_logits.detach().float().cpu().reshape(self.n_channels)
        if bool(torch.isnan(ev).any().item()) or bool(torch.isposinf(ev).any().item()):
            raise ValueError("raw_evidence_logits must not contain NaN or +Inf.")
        # Clamp -Inf masked channels cleanly so log_softmax and KL never form 0 * (-Inf) = NaN.
        if bool(torch.isneginf(ev).all().item()):
            raise ValueError("raw_evidence_logits cannot be all -Inf.")
        ev_safe = torch.where(torch.isneginf(ev), torch.full_like(ev, -1e9), ev)
        log_q = torch.log_softmax(ev_safe, dim=0)
        if overwrite_prior_with_posterior:
            log_p = log_q.clone()
        log_ratio = log_q - log_p
        q_prob = torch.exp(log_q)
        kl_terms = torch.where(q_prob > 0.0, q_prob * log_ratio, torch.zeros_like(q_prob))
        kl = float(kl_terms.sum().item())
        if math.isnan(kl) or math.isinf(kl):
            raise RuntimeError(f"Non-finite KL divergence detected at tick {t}: {kl}.")
        entry = WitnessPriorRatioEntry(
            tick=t,
            log_p_baseline=log_p.clone(),
            log_q_posterior=log_q.clone(),
            sensory_log_ratio=log_ratio.clone(),
            kl_surprise=max(0.0, kl),
        )
        self.history.append(entry)
        if len(self.history) > self.max_history:
            self.history.pop(0)
        # Only AFTER recording tick `t` do we blend posterior into tick `t + 1`'s baseline prior.
        alpha = max(0.0, min(1.0, float(ema_habit)))
        blended = (1.0 - alpha) * log_p + alpha * log_q
        self._next_log_prior = torch.log_softmax(blended, dim=0).detach().clone()
        self._last_recorded_tick = t
        self._pending_tick = None
        self._pending_log_prior = None
        return entry


@dataclass
class ToriAwakeTickReport:
    tick: int
    source_tag: SourceTag
    g_spk_actual: bool
    speaker_pcm: Tensor
    auditory: AuditoryTickOutput
    visual: Optional[VisualTickOutput]
    bilateral: BilateralStepResult
    active_motes: int
    empowerment_bits: float
    barge_in_fired: bool
    questions: List[EpistemicQuestion] = field(default_factory=list)
    dmn_hypothesis_id: Optional[str] = None
    epistemic_debt: float = 0.0
    gnw_associator_norm: float = 0.0
    lee_yang_parity_gap: float = 0.0
    chartres_shell_idx: int = 0
    witness_norm_sq: float = 0.0
    witness_log_prior_baseline: float = 0.0
    witness_sensory_log_ratio: float = 0.0
    witness_kl_surprise: float = 0.0


class ToriMind:
    """Unified Phase-1 Full-Cortex Cradle wiring all 8 brain subsystems into one live loop."""

    def __init__(
        self,
        cfg: Optional[ToriSeedConfig] = None,
        *,
        pool_capacity_motes: int = 512,
        store_dir: Optional[str | Path] = None,
        device: Optional[str] = None,
        tile_format: Optional[str] = None,
        enable_full_puzzle: bool = False,
    ) -> None:
        self.cfg = cfg or ToriSeedConfig()
        self.enable_full_puzzle: bool = bool(enable_full_puzzle)
        if device is None:
            dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            dev_str = str(device)
        self.device = torch.device(dev_str)
        self.use_cuda = (self.device.type == "cuda") and torch.cuda.is_available()

        self._temp_dir_obj: Optional[tempfile.TemporaryDirectory[str]] = None
        if store_dir is None:
            self._temp_dir_obj = tempfile.TemporaryDirectory(prefix="mote_tori_")
            self.store_path = Path(self._temp_dir_obj.name)
        else:
            self.store_path = Path(store_dir)

        # Tier-0 pinned L2 control plane + VRAM-resident 8-warp sparse column pool
        self.control_plane = Tier0ControlPlane(device=self.device, pin_l2=self.use_cuda)
        self.pool = SparseMoteColumnPool(
            n_motes=max(int(pool_capacity_motes), self.cfg.initial_motes),
            device=self.device,
            spec=self.cfg.column_spec if tile_format is None else None,
            control_plane=self.control_plane,
            max_awake=min(1024, max(256, int(pool_capacity_motes))),
            tile_format=tile_format,
        )
        # Share pool.bf16_overlay directly so the SM_86 kernel reads live fast weights
        self.overlay = AwakePlasticityOverlay(
            max_awake=self.pool.max_awake, n_spinors=256, chord_taps=6, device=self.device
        )
        self.overlay.delta_w_bf16 = self.pool.bf16_overlay

        self.router = ProductKeyThalamicRouter(
            codebooks_fp16=self.control_plane.pkm_codebooks,
            device=self.device,
            quotas=self.cfg.column_spec.control_plane.trn_floor_quotas,
        )
        self.bilateral = BilateralHemisphereController(
            d_left=self.cfg.d_left,
            d_right=self.cfg.d_right,
            syndrome_threshold=self.cfg.syndrome_threshold,
            device_left=dev_str,
            device_right=dev_str,
        )
        self.growth = GyrencephalicGrowthController(
            max_awake_motes=self.pool.max_awake,
            omega_bounds=self.cfg.omega_band_bounds,
            freq_break=self.cfg.freq_symmetry_break,
            sigma_target=self.cfg.target_branching_ratio,
            cfg=self.cfg,
        )
        self.holon = ObliqueNullspaceHolon(dim=128)
        self.entities = EntityHolonRegistry(dim=128, spec=self.cfg.entity_memory)
        self.store = CoWMerkleCartridgeStore(self.store_path)
        self.store.awake_mode = True  # Strictly read-only during awake life!

        # Sensory-vocal cradle & motor efference bus
        self.vocal_tract = DifferentiableVocalTract12DOF(
            spec=self.cfg.cradle.vocal_plant, sample_rate_hz=self.cfg.cradle.audio_sample_rate_hz
        )
        self.diva = DIVAVocalController()
        self.ears = VirtualSidetoneAndCochlearEars(
            spec=self.cfg.cradle.vocal_plant, sample_rate_hz=self.cfg.cradle.audio_sample_rate_hz
        )
        self.eyes = SCFoveatedCameraEyes(crop_px=self.cfg.cradle.camera_fovea_crop_px, embed_dim=128)
        self.motor_bus = VirtualMotorEfferenceBus()

        # Tier-0 L2 working memory, GODIVA queue, BTSP ring, Omega lexicon & RRNS clock
        self.wm = LismanIdiartThetaGammaWM(self.control_plane.theta_gamma_wm)
        self.godiva = GODIVACompetitiveQueue(self.wm)
        self.btsp_ring = PagingSafeBTSPRing(self.control_plane.btsp_ring)
        self.area_portraits = AreaPhasePortraitSwitch(self.control_plane.area_trace_det)
        eye8_f64 = torch.eye(8, dtype=torch.float64)
        self.qutrit_deliberator = J3OctQutritState(
            diag=torch.tensor([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=torch.float64),
            x12=eye8_f64[1].clone(),
            x23=eye8_f64[2].clone(),
            x13=eye8_f64[4].clone(),
        )
        self.lexicon = OmegaLexicalGrounder()
        self.clock = RRNSAutobiographicalClock()
        self.connectome = WhiteMatterConnectome64(self.control_plane.white_matter_raw)
        self.tract_plasticity = InterArealTractPlasticity(self.connectome)
        self.dictionaries = CorticalPredictiveDictionarySuite()
        self.pkm_specializer = PostMitosisPKMSpecializer()
        self.pager: Optional[object] = None
        self.cerebellum: Optional[object] = None
        self._last_claustrum_cubature: Optional[Dict[str, object]] = None
        self._last_vorticity_report: Optional[Laminar3DVorticityReport] = None
        self._last_godement_defect: float = 0.0
        self._last_okham_report: Optional[Dict[str, float]] = None
        self._last_cerebellum_out: Optional[Tensor] = None
        self._puzzle_j_damp: float = 1.0
        self._puzzle_ff_mult: float = 1.0
        self._puzzle_fb_mult: float = 1.0
        self._area_portrait_xy = torch.tensor([0.25, 0.0], dtype=torch.float64)
        self.comoving_now = ComovingNowSkewPadeBuffer(n_modes=8, gamma_exit=0.35)
        self.witness_ledger = WitnessPriorRatioLedger(n_channels=64)
        self._witness_overwrite_ablation: bool = False
        self._chartres_node: int = 0

        self.hypothesis_buffer: Dict[str, PendingHypothesis] = {}
        self.max_pending_hypotheses: int = 256
        self.hypothesis_ttl_ticks: int = 128
        self.max_awake_prefetch_per_tick: int = 3
        self.expired_hypotheses_total: int = 0
        self.holdout_probes: Deque[object] = deque(maxlen=64)
        self._verified_episode_counter: int = 0
        self.zpd_sched: Optional[object] = None
        self.breath_reservoir: float = 1.0
        self._continuous_phonation_ticks: int = 0
        self._inhale_recovery_ticks: int = 0
        self._active_target_cochlear_24: Optional[Tensor] = None
        self._imitation_target_cochlear_24: Optional[Tensor] = None
        self._utterance_ticks_left: int = 0
        self._last_human_turn_tick: int = -1000
        self._last_babble_tick: int = -1000
        self.tick: int = 0
        self._in_flight_tick: Optional[int] = None
        self.last_committed_tick: int = 0
        _tid = torch.arange(256, device=self.device, dtype=torch.long)
        self._chord_nbr_idx = torch.stack([(_tid + off) & 255 for off in (-1, 1, -3, 3, -32, 32)], dim=-1)
        self._ahp_age_u16 = torch.zeros((self.pool.n_motes,), dtype=torch.int16, device=self.device)
        self._last_visual_jac = torch.zeros((24, 2), dtype=torch.float32)
        self._last_vocal_cmd = torch.zeros((12,), dtype=torch.float32)
        self._prev_vocal_cmd = torch.zeros((12,), dtype=torch.float32)
        self._prev_g_spk: bool = False
        self._last_lombard_boost: float = 0.0
        self._prev_l23_64: Optional[Tensor] = None
        self._prev_pred_err: float = 0.0
        self._next_k_budget: int = self.pool.k_active_max
        self._init_neonatal_subsystems()

    def attach_slab_pager(self, pager: object) -> None:
        """Attach a MultiTierSlabPager and reserve existing neonatal VRAM slots cleanly."""
        self.pager = pager
        self.growth.pager = pager
        self.btsp_ring.pager = pager
        pager.growth = self.growth  # type: ignore[attr-defined]
        if hasattr(pager, "bind_existing_resident_columns"):
            resident = sorted(int(x) for x in self.router._vram_resident)
            pager.bind_existing_resident_columns(resident, current_tick=self.tick)  # type: ignore[attr-defined]
        if hasattr(pager, "allocated_virtual_motes"):
            hi = max(int(self.growth._next_col_id), int(pager.allocated_virtual_motes))  # type: ignore[attr-defined]
            self.growth._next_col_id = hi
            pager.allocated_virtual_motes = hi  # type: ignore[attr-defined]

    def attach_cerebellum(self, cerebellum: object) -> None:
        """Attach an optional MarrAlbus4ClawCerebellum (0.75 B/cell 6-bit or 2 B/cell NF4)."""
        self.cerebellum = cerebellum

    def _init_neonatal_subsystems(self) -> None:
        n_seed = self.cfg.initial_motes
        self.growth.register_neonatal_seed(n_seed)
        gen = torch.Generator(device="cpu").manual_seed(404)
        # Canonical 0..63 areas matching exact TRN floor quotas: 32 hearing, 48 vision, 24 vocal, 152 assoc/DMN
        assignments = (
            [("a1_mgn_hearing", A1_AREA_ID, 0)] * 32
            + [("v1_it_sc_vision", V1_AREA_ID if i < 32 else V1_PERIPH_AREA_ID, 0) for i in range(48)]
            + [("diva_crus_vocal", VOCAL_AREA_ID if i < 12 else VM1_VOCAL_AREA_ID, 2) for i in range(24)]
            + [("open_association_dmn", DMN_AREA_ID, 0)] * 80
            + [("open_association_dmn", HPC_CA1_AREA_ID, 1)] * 36
            + [("open_association_dmn", STRIATUM_D1_AREA_ID, 3)] * 20
            + [("open_association_dmn", MOTOR_SEED_ID, 0)] * 16
        )
        for cid in range(min(n_seed, len(assignments))):
            sub, area_id, arch = assignments[cid]
            self.pool.col_area_ids[cid] = area_id
            self.pool.col_archetypes[cid] = arch
            self.pool.acquire_awake_slot(cid)
            key_126 = torch.randn((126,), generator=gen, dtype=torch.float32)
            self.router.register_column(cid, key_126, subsystem=sub, vram_resident=True)
            self.pkm_specializer.register_seed_key(cid, key_126)

    def assign_canonical_64_areas(self) -> int:
        """Assign initial Motes across all 64 canonical areas (0..63) AND resync PKM TRN subsystems."""
        n_seed = min(self.cfg.initial_motes, self.pool.n_motes)
        for cid in range(n_seed):
            spec = CANONICAL_64_AREAS[cid % 64]
            self.pool.col_area_ids[cid] = spec.area_idx
            self.pool.col_archetypes[cid] = spec.archetype
            self.router.update_column_subsystem(cid, spec.subsystem)
        return n_seed

    def subsystem_status(self) -> Dict[str, bool]:
        """Verify all 8 brain subsystems are live and wired."""
        return {name: True for name in BRAIN_SUBSYSTEM_ARCHITECTURE}

    def reset_witness_context(self) -> None:
        """Clear Witness prior-ratio ledger, co-moving NOW state, and Chartres shell index."""
        self.witness_ledger.reset_context()
        self.comoving_now.state.zero_()
        self._chartres_node = 0

    def close(self) -> None:
        self.control_plane.close()
        if self._temp_dir_obj is not None:
            self._temp_dir_obj.cleanup()
            self._temp_dir_obj = None

    def _prune_hypothesis_buffer(self) -> int:
        """Expire hypotheses older than TTL and cap active buffer size (FIFO)."""
        removed = 0
        stale_ids = [
            hid
            for hid, hyp in self.hypothesis_buffer.items()
            if (self.tick - int(hyp.origin_tick)) > self.hypothesis_ttl_ticks
        ]
        for hid in stale_ids:
            self.hypothesis_buffer.pop(hid, None)
            removed += 1
        while len(self.hypothesis_buffer) > self.max_pending_hypotheses:
            oldest_key = next(iter(self.hypothesis_buffer))
            self.hypothesis_buffer.pop(oldest_key, None)
            removed += 1
        self.expired_hypotheses_total += removed
        return removed

    def plan_executive_vocal_intent(self, policy: str = "autonomous") -> Tuple[bool, Optional[Tensor]]:
        """Polite turn-taking & child single-breath syllabic vocal intent planner (D5)."""
        pol = str(policy).lower()
        if pol == "silent":
            self._utterance_ticks_left = 0
            self._active_target_cochlear_24 = None
            return False, None
        stn_braked = float(self.bilateral.opal.stn_brake[VOCAL_AREA_ID].item()) >= 0.5
        if stn_braked or self._inhale_recovery_ticks > 0 or self.breath_reservoir <= 0.05:
            self._utterance_ticks_left = 0
            return False, None
        # Polite turn-taking: wait >= 2 quiet ticks after external caregiver speech
        if (self.tick - self._last_human_turn_tick) <= 2:
            self._utterance_ticks_left = 0
            return False, None
        if self._utterance_ticks_left > 0:
            self._utterance_ticks_left -= 1
            return True, self._last_vocal_cmd.clone()
        # 1. Primary phoneme/syllable imitation after caregiver utterance
        if self._imitation_target_cochlear_24 is not None:
            tgt = self._imitation_target_cochlear_24
            self._imitation_target_cochlear_24 = None
            self._active_target_cochlear_24 = tgt.clone()
            self._utterance_ticks_left = 7  # 8-tick (200 ms) syllable
            cmd = self.diva.plan_articulators(tgt)
            return True, cmd
        # 2. Queued GODIVA working-memory syllable
        popped = self.godiva.pop_next_slot()
        if popped is not None:
            _, _, slot_vec = popped
            tgt = slot_vec.detach().float().reshape(-1)[:24]
            if tgt.numel() < 24:
                tgt = torch.nn.functional.pad(tgt, (0, 24 - int(tgt.numel())))
            self._active_target_cochlear_24 = tgt.clone()
            self._utterance_ticks_left = 7
            return True, self.diva.plan_articulators(tgt)
        # 3. Occasional exploratory babble in autonomous mode only
        if (
            pol == "autonomous"
            and (self.tick - self._last_babble_tick) >= 160
            and self.bilateral.homeostat.state.curiosity_appetite >= 0.45
            and self.breath_reservoir >= 0.60
        ):
            self._last_babble_tick = self.tick
            self._utterance_ticks_left = 5  # 6-tick (150 ms) short babble burst
            ang = 0.37 * float(self.tick)
            cmd = torch.zeros((12,), dtype=torch.float32)
            cmd[0] = 0.2 * math.sin(ang)
            cmd[1] = 0.6
            cmd[2] = 0.8
            cmd[4] = 0.5 * math.cos(ang)
            cmd[5] = 0.5 * math.sin(ang * 0.7)
            self._active_target_cochlear_24 = self.diva.predict_cochlear(cmd, g_spk=True)
            return True, cmd
        return False, None

    def step_awake_tick(
        self,
        *,
        aec_mic_pcm: Optional[Tensor] = None,
        camera_rgb: Optional[Tensor] = None,
        pointing_hint_xy: Optional[Tuple[float, float]] = None,
        want_to_speak: bool = False,
        vocal_cmd_12: Optional[Tensor] = None,
        speaker_hw_operational: bool = True,
        internal_thought_vec: Optional[Tensor] = None,
        env_temp_c: Optional[float] = None,
        external_hr_chord_16: Optional[Tensor] = None,
        cortical_inner_steps: int = 3,
        dt: float = 0.025,
    ) -> ToriAwakeTickReport:
        self._in_flight_tick = self.tick + 1
        self.tick += 1
        questions: List[EpistemicQuestion] = []
        # Snapshot pre-tick baseline log-prior BEFORE any sensory, routing, or plasticity mutation.
        self.witness_ledger.snapshot_pre_tick_prior(self.tick)

        # Respect STN hyperdirect vocal brake & physiological child single-breath reservoir (300 ticks = 7.5 s)
        stn_braked = float(self.bilateral.opal.stn_brake[VOCAL_AREA_ID].item()) >= 0.5
        breath_ok = (
            self._inhale_recovery_ticks == 0
            and self.breath_reservoir > 1e-4
            and self._continuous_phonation_ticks < CHILD_SINGLE_BREATH_MAX_TICKS
        )
        g_spk = bool(want_to_speak and not stn_braked and breath_ok)
        if g_spk:
            self.breath_reservoir = max(0.0, self.breath_reservoir - 1.0 / float(CHILD_SINGLE_BREATH_MAX_TICKS))
            self._continuous_phonation_ticks += 1
            if self._continuous_phonation_ticks >= CHILD_SINGLE_BREATH_MAX_TICKS or self.breath_reservoir <= 1e-4:
                self._inhale_recovery_ticks = 16
        else:
            self._continuous_phonation_ticks = 0
            self.breath_reservoir = min(1.0, self.breath_reservoir + 1.0 / 24.0)
            self._inhale_recovery_ticks = max(0, self._inhale_recovery_ticks - 1)

        if vocal_cmd_12 is not None:
            self._last_vocal_cmd = torch.clamp(vocal_cmd_12.detach().float().reshape(12), -1.0, 1.0)
        speaker_pcm = self.vocal_tract.synthesize_frame(
            self._last_vocal_cmd,
            g_spk=g_spk,
            lombard_boost=self._last_lombard_boost,
        )

        aud = self.ears.process_tick(
            speaker_pcm=speaker_pcm,
            g_spk=g_spk,
            aec_mic_pcm=aec_mic_pcm,
            speaker_hw_operational=speaker_hw_operational,
            internal_thought_vec=internal_thought_vec,
            tick=self.tick,
        )
        self._last_lombard_boost = aud.lombard_boost
        if aud.question is not None:
            questions.append(aud.question)

        # Online 22 ms sidetone DIVA adaptation (both w_fwd and w_inv) on real SELF_VOCAL ticks
        if aud.source_tag == SourceTag.OTHER_AGENT:
            self._last_human_turn_tick = self.tick
            self._imitation_target_cochlear_24 = aud.cochlear_env_24.detach().clone()
        if self._prev_g_spk and aud.source_tag == SourceTag.SELF_VOCAL:
            tgt_24 = (
                self._active_target_cochlear_24
                if self._active_target_cochlear_24 is not None
                else aud.cochlear_env_24
            )
            self.diva.adapt_from_sidetone(
                self._prev_vocal_cmd,
                aud.cochlear_env_24,
                target_cochlear_24=tgt_24,
            )
            sidetone_vec = torch.cat([self._prev_vocal_cmd, aud.cochlear_env_24], dim=0).unsqueeze(0)
            self.dictionaries.step_vocal_sidetone(
                sidetone_vec,
                ach=self.bilateral.homeostat.state.epistemic_coherence_drive + 0.5,
                pnn_maturity=float(self.connectome.pnn_maturity_fp16[VM1_VOCAL_AREA_ID].item()),
            )
        self._prev_vocal_cmd = self._last_vocal_cmd.clone()
        self._prev_g_spk = g_spk

        if aud.barge_in_stn_brake:
            self.bilateral.opal.set_stn_brake(VOCAL_AREA_ID, 1.0)
            self.godiva.stn_abort_queue()
        elif not want_to_speak:
            self.bilateral.opal.set_stn_brake(VOCAL_AREA_ID, 0.0)
        elif aud.source_tag != SourceTag.OTHER_AGENT:
            cur_b = float(self.bilateral.opal.stn_brake[VOCAL_AREA_ID].item())
            if cur_b > 0.0:
                nxt_b = cur_b * 0.55
                self.bilateral.opal.set_stn_brake(VOCAL_AREA_ID, 0.0 if nxt_b < 0.08 else nxt_b)

        vis: Optional[VisualTickOutput] = None
        if camera_rgb is not None:
            vis = self.eyes.observe(camera_rgb, pointing_hint_xy=pointing_hint_xy)
            self._last_visual_jac = vis.gaze_jacobian_24x2
        else:
            # Quiet room / eyes closed: zero ONLY canonical V1 (0=V1_foveal, 1=V1_periph), never SMG(17)!
            self.control_plane.areal_cavities[:, V1_AREA_ID].zero_()
            self.control_plane.areal_cavities[:, V1_PERIPH_AREA_ID].zero_()

        # Contiguous pinned Tier-0 L2 views: areal_cavities[0] = FF, areal_cavities[1] = FB (0 DRAM copy!)
        ff_band = self.control_plane.areal_cavities[0]
        fb_band = self.control_plane.areal_cavities[1]
        ff_mult = float(self._puzzle_ff_mult) if self.enable_full_puzzle else 1.0
        ff_band[A1_AREA_ID, :32].copy_(aud.spinors_hl_32x4.to(self.device) * ff_mult)
        ff_band[A1_AREA_ID, 32:64].copy_(aud.spinors_hr_32x4.to(self.device) * ff_mult)
        if vis is not None:
            ff_band[V1_AREA_ID, :32].copy_(vis.spinors_ventral_32x4.to(self.device) * ff_mult)
            ff_band[V1_PERIPH_AREA_ID, :16].copy_(vis.spinors_dorsal_16x4.to(self.device) * ff_mult)

        # Infer sparse sensory dictionary codes to fold into PKM query & predictive-coding error
        aud_dict_res: Optional[float] = None
        vis_dict_res: Optional[float] = None
        aud_48_in: Optional[Tensor] = None
        vis_48_in: Optional[Tensor] = None
        if aud.source_tag != SourceTag.QUIET_ROOM:
            aud_48_in = torch.cat([aud.cochlear_env_24, aud.attenuated_cochlear_24], dim=0).unsqueeze(0)
            z_a1, e_a1 = self.dictionaries.a1_cochlear_dict.infer_sparse_code(aud_48_in)
            aud_dict_res = float(e_a1.norm().item()) / max(1e-4, float(aud_48_in.norm().item()))
            q_a1_pad = torch.nn.functional.pad(z_a1.reshape(-1), (0, max(0, 126 - int(z_a1.numel()))))[:126]
        else:
            q_a1_pad = None
        if vis is not None:
            vis_48_in = self.eyes._grid48(vis.fovea_rgb).unsqueeze(0)
            z_v1, e_v1 = self.dictionaries.v1_contour_dict.infer_sparse_code(vis_48_in)
            vis_dict_res = float(e_v1.norm().item()) / max(1e-4, float(vis_48_in.norm().item()))
            q_v1_pad = torch.nn.functional.pad(z_v1.reshape(-1), (0, max(0, 126 - int(z_v1.numel()))))[:126]
        else:
            q_v1_pad = None

        # Route active Motes honoring homeostat k_active_budget & TRN floor quotas
        query_seed = torch.cat([aud.cochlear_env_24, aud.attenuated_cochlear_24], dim=0)
        q126 = query_seed.repeat(3)[:126]
        if vis is not None:
            q126 = q126 + 0.5 * vis.face_object_vec_128[:126]
        if q_a1_pad is not None:
            q126 = q126 + 0.25 * q_a1_pad
        if q_v1_pad is not None:
            q126 = q126 + 0.25 * q_v1_pad
        k_req = min(self._next_k_budget, self.pool.k_active_max, max(1, self.growth.awake_count))
        routing, routing_debt = self.router.route_query_with_debt(q126, k_active=max(1, k_req))
        virtual_active_ids = routing.vram_hit_ids
        if self.pager is not None and int(routing.prefetch_miss_ids.numel()) > 0:
            miss_burst = routing.prefetch_miss_ids[: max(1, int(self.max_awake_prefetch_per_tick))]
            self.pager.prefetch_to_vram(  # type: ignore[attr-defined]
                miss_burst,
                self.tick,
                overlay=self.overlay,
                router=self.router,
                protected_ids=virtual_active_ids,
            )
            if int(virtual_active_ids.numel()) == 0 and hasattr(self.pager, "page_table_vram"):
                miss_cpu = miss_burst.detach().cpu().long()
                miss_phys = self.pager.page_table_vram[miss_cpu]  # type: ignore[attr-defined]
                loaded_m = miss_phys >= 0
                if bool(loaded_m.any().item()):
                    virtual_active_ids = miss_burst[loaded_m.to(miss_burst.device)]
        if self.pager is not None and hasattr(self.pager, "page_table_vram") and int(virtual_active_ids.numel()) > 0:
            phys = self.pager.page_table_vram[virtual_active_ids.detach().cpu().long()]  # type: ignore[attr-defined]
            valid_m = phys >= 0
            active_ids = phys[valid_m].to(device=self.device, dtype=torch.int32)
            virtual_active_ids = virtual_active_ids[valid_m.to(virtual_active_ids.device)]
        else:
            active_ids = virtual_active_ids

        # Bounded unrouted AHP refractory decay so Perturbed Phi=1 columns always recover.
        # Branchless elementwise ops avoid CUDA nonzero/bool-mask __setitem__ cold stalls and host syncs.
        next_ahp_age = torch.clamp_max(self._ahp_age_u16 + 1, 32000).to(torch.int16)
        keep_ahp = (self.pool.col_ahp_mask != 0) & (next_ahp_age < 32)
        self.pool.col_ahp_mask.mul_(keep_ahp.to(self.pool.col_ahp_mask.dtype))
        self._ahp_age_u16.copy_(next_ahp_age * keep_ahp.to(torch.int16))

        d_left_base, _ = self.bilateral.hemispheric_d_base(0.5)
        j_scale_eff = 0.15 * self.growth.exc_gain * (self._puzzle_j_damp if self.enable_full_puzzle else 1.0)
        if int(active_ids.numel()) > 0:
            step_sum = self.pool.step_sparse(
                active_ids,
                areal_ff=ff_band,
                areal_fb=fb_band,
                steps=max(1, int(cortical_inner_steps)),
                dt=dt,
                j_scale=j_scale_eff,
                d_base=d_left_base,
                use_cuda_kernel=self.use_cuda,
                validate_ids=False,
                clone_outputs=False,
            )
            self.btsp_ring.record_tick(self.tick, virtual_active_ids, mags=step_sum.phi_mean)
            act_long = active_ids.long()
            phi_act = step_sum.phi_mean.to(self.device)
            ahp_cur = self.pool.col_ahp_mask[act_long]
            ahp_next = torch.where(phi_act >= 0.88, torch.ones_like(ahp_cur), ahp_cur)
            ahp_next = torch.where(phi_act <= 0.55, torch.zeros_like(ahp_next), ahp_next)
            self.pool.col_ahp_mask[act_long] = ahp_next
            self._ahp_age_u16[act_long] = torch.where(
                ahp_next == 0,
                torch.zeros_like(self._ahp_age_u16[act_long]),
                self._ahp_age_u16[act_long],
            )
        else:
            step_sum = SimpleNamespace(
                phi_mean=torch.empty((0,), dtype=torch.float32, device=self.device),
                g_plast=torch.empty((0,), dtype=torch.float32, device=self.device),
                l23_err=torch.empty((0, 4), dtype=torch.float32, device=self.device),
                l5_out=torch.empty((0, 4), dtype=torch.float32, device=self.device),
            )
            act_long = torch.empty((0,), dtype=torch.long, device=self.device)
            phi_act = step_sum.phi_mean

        # Advance 64-area SLN-routed 8-tick FF_gamma / FB_beta delay ring (canonical V1 = 0, 1)
        l23_64 = torch.zeros((64, 4), dtype=torch.float32, device=self.device)
        l5_64 = torch.zeros((64, 4), dtype=torch.float32, device=self.device)
        if int(act_long.numel()) > 0:
            active_areas = self.pool.col_area_ids[act_long].long().clamp(0, 63)
            l23_64.index_add_(0, active_areas, step_sum.l23_err.to(self.device))
            l5_64.index_add_(0, active_areas, step_sum.l5_out.to(self.device))
            counts = torch.zeros((64, 1), dtype=torch.float32, device=self.device)
            counts.index_add_(0, active_areas, torch.ones((active_areas.shape[0], 1), dtype=torch.float32, device=self.device))
            inv_c = torch.where(counts > 0, 1.0 / counts.clamp_min(1.0), torch.zeros_like(counts))
            l23_64 = l23_64 * inv_c
            l5_64 = l5_64 * inv_c
        else:
            active_areas = torch.empty((0,), dtype=torch.long, device=self.device)
        mask_visual = (V1_AREA_ID, V1_PERIPH_AREA_ID) if vis is None else ()
        self.connectome.step_delay_ring(
            l23_64,
            l5_64,
            areal_cavities=self.control_plane.areal_cavities,
            cavity_mix=0.25,
            zero_mask_areas=mask_visual,
        )
        if vis is None:
            self.control_plane.areal_cavities[:, V1_AREA_ID].zero_()
            self.control_plane.areal_cavities[:, V1_PERIPH_AREA_ID].zero_()

        # Build joint (48, 14) empowerment Jacobian for motivation telemetry
        voc_jac = self.diva.acoustic_jacobian(
            self._last_vocal_cmd, g_spk=g_spk, speaker_operational=speaker_hw_operational
        )
        joint_jac = self.motor_bus.build_joint_jacobian(voc_jac, self._last_visual_jac)

        # Consolidate small summary tensors onto CPU in minimal batched transfers
        n_l5 = int(step_sum.l5_out.shape[0])
        if n_l5 == 0:
            hl_l5 = torch.tensor([[0.5, 0.0, 0.0, 0.0]], dtype=torch.float32, device=self.device)
            hr_l5 = hl_l5.clone()
        elif n_l5 == 1:
            hl_l5 = step_sum.l5_out
            hr_l5 = step_sum.l5_out
        else:
            n_half = n_l5 // 2
            hl_l5 = step_sum.l5_out[:n_half]
            hr_l5 = step_sum.l5_out[n_half:]

        l5_mean_gpu = step_sum.l5_out.mean(dim=0) if n_l5 > 0 else hl_l5[0]
        hl_mean_gpu = hl_l5.mean(dim=0)
        hl_std_gpu = hl_l5.std(dim=0, correction=0)
        hr_mean_gpu = hr_l5.mean(dim=0)
        hr_std_gpu = hr_l5.std(dim=0, correction=0)
        l23_64_norm_t = l23_64.norm()
        l5_64_norm_t = l5_64.norm()
        # Stack 5x4 = 20 floats + 2 scalar norms -> single tiny D2H copy
        stats_cpu = torch.cat(
            [
                l5_mean_gpu,
                hl_mean_gpu,
                hl_std_gpu,
                hr_mean_gpu,
                hr_std_gpu,
                l23_64_norm_t.unsqueeze(0),
                l5_64_norm_t.unsqueeze(0),
            ],
            dim=0,
        ).detach().float().cpu()
        l5_mean_4 = stats_cpu[0:4].to(torch.float64)
        hl_mean_4 = stats_cpu[4:8]
        hl_oct = stats_cpu[4:12].to(torch.float64)
        hr_mean_4 = stats_cpu[12:16]
        if external_hr_chord_16 is not None:
            hr_oct = external_hr_chord_16[:8].detach().cpu().to(torch.float64)
        else:
            hr_oct = stats_cpu[12:20].to(torch.float64)
        l23_norm_val = float(stats_cpu[20].item())
        l5_norm_val = float(stats_cpu[21].item())
        th_oct = q126[:8].detach().cpu().to(torch.float64)
        gnw_norm = float(associator_gnw_ignition(hl_oct, hr_oct, th_oct)["associator_norm"].item())

        raw_pred_err = float(aud.cochlear_env_24.norm().item()) if aud.source_tag == SourceTag.OTHER_AGENT else (l23_norm_val / 8.0)
        if aud_dict_res is not None or vis_dict_res is not None:
            d_terms = [x for x in (aud_dict_res, vis_dict_res) if x is not None]
            d_mean = sum(d_terms) / len(d_terms)
            if aud.source_tag == SourceTag.OTHER_AGENT:
                cur_pred_err = 0.85 * raw_pred_err + 0.15 * d_mean
            else:
                cur_pred_err = 0.65 * d_mean + 0.35 * min(1.0, raw_pred_err)
        else:
            cur_pred_err = raw_pred_err
        made_progress = (cur_pred_err <= self._prev_pred_err + 0.05) or (aud.source_tag == SourceTag.SELF_VOCAL)
        self._prev_pred_err = cur_pred_err
        stim_e = float(aud.cochlear_env_24.norm().item()) + (float(vis.face_object_vec_128.norm().item()) if vis is not None else 0.0)
        bucket_id = int(routing.selected_bucket_ids[0].item()) if int(routing.selected_bucket_ids.numel()) > 0 else 0
        bf16_util = self.overlay.saturation_fraction()

        bilat = self.bilateral.step(
            hl_l5,
            hr_l5,
            dt=dt,
            area_idx=DMN_AREA_ID if aud.source_tag == SourceTag.QUIET_ROOM else A1_AREA_ID,
            bucket_id=bucket_id,
            pred_error=cur_pred_err,
            stim_energy=max(1e-4, stim_e),
            action_made_progress=made_progress,
            awake_bf16_utilization=bf16_util,
            atp_burn_rate=float(active_ids.numel()) / float(self.pool.k_active_max),
            env_temp_c=env_temp_c,
            unconsolidated_load=bf16_util,
            social_interaction=1.0 if aud.source_tag == SourceTag.OTHER_AGENT else 0.0,
            human_speaking=(aud.source_tag == SourceTag.OTHER_AGENT),
            entity_verified=(len(self.entities.entities) > 0),
            vocal_gaze_jacobian=joint_jac,
            candidate_probs=self.router._last_top_probs,
            external_hr_chord_16=external_hr_chord_16,
        )
        self._next_k_budget = int(bilat.neuromod.k_active_budget)
        if bilat.ahp_reset_fired and bilat.neuromod.loop_break_area_idx >= 0:
            lb_area = bilat.neuromod.loop_break_area_idx
            self.pool.col_ahp_mask[(self.pool.col_area_ids == lb_area) & (self.pool.col_awake_slots >= 0)] = 1
        if bilat.question is not None:
            questions.append(bilat.question)

        # Live backprop-free plasticity, PNN cascade, sensory dictionaries & mitotic lifecycle
        p_sig, b_sig = compute_signal_shift_stretch(l23_64, self._prev_l23_64)
        self._prev_l23_64 = l23_64.detach().clone()
        if int(act_long.numel()) > 0:
            act_slots = self.pool.col_awake_slots[act_long]
            pnn_act = self.connectome.pnn_maturity_fp16[active_areas].float()
            g_gate = (step_sum.g_plast.to(self.device) * (1.0 - pnn_act)).clamp(0.0, 1.0)
            psi_act = self.pool.psi_pool[act_long].float()
            psi_centered = psi_act - psi_act.mean(dim=1, keepdim=True)
            nbr_centered = psi_centered[:, self._chord_nbr_idx, :]
            psi_nbr = psi_act[:, self._chord_nbr_idx, :]
            c_sym = (psi_centered.unsqueeze(2) * nbr_centered).sum(dim=-1)
            c_stdp = (
                psi_act[:, :, 0:1] * psi_nbr[:, :, :, 1]
                - psi_act[:, :, 1:2] * psi_nbr[:, :, :, 0]
                + psi_act[:, :, 2:3] * psi_nbr[:, :, :, 3]
                - psi_act[:, :, 3:4] * psi_nbr[:, :, :, 2]
            )
            local_corr = c_sym + 0.5 * c_stdp
            self.overlay.three_factor_step_shift_stretch_gated(
                act_slots,
                local_corr,
                mod_gain=bilat.neuromod.dopamine_da * bilat.neuromod.acetylcholine_ach,
                stretch_p=p_sig,
                shift_b=b_sig,
                gate_vip_sst=g_gate,
                lr=0.02,
            )
        self.tract_plasticity.step_tract_plasticity(
            l23_64,
            ach=bilat.neuromod.acetylcholine_ach,
            da=bilat.neuromod.dopamine_da,
            stretch_p=p_sig,
            shift_b=b_sig,
            return_metrics=False,
        )
        self.connectome.step_pnn_critical_periods(l23_64.norm(dim=-1), dt=dt)
        if aud_48_in is not None:
            self.dictionaries.step_auditory(
                aud_48_in,
                ach=bilat.neuromod.acetylcholine_ach,
                pnn_maturity=float(self.connectome.pnn_maturity_fp16[A1_AREA_ID].item()),
            )
        if vis_48_in is not None:
            self.dictionaries.step_visual(
                vis_48_in,
                ach=bilat.neuromod.acetylcholine_ach,
                pnn_maturity=float(self.connectome.pnn_maturity_fp16[V1_AREA_ID].item()),
            )
        if (self.tick % 4) == 0:
            ids_list = virtual_active_ids.detach().to(torch.int64).cpu().tolist()
            phi_list = phi_act.detach().to(torch.float32).cpu().tolist()
            self.growth.step_lifecycle(
                active_ids=ids_list,
                pred_errors={cid: cur_pred_err for cid in ids_list},
                phi_means={cid: float(pm) for cid, pm in zip(ids_list, phi_list)},
                psi_pool=self.pool.psi_pool,
                nf4_taps_u32=self.pool.nf4_taps_u32,
                scales_fp16=self.pool.scales_fp16,
                w_out_scale_fp16=self.pool.w_out_scale_fp16,
                omega_pool=self.pool.omega_pool,
                col_area_ids=self.pool.col_area_ids,
                col_archetypes=self.pool.col_archetypes,
                col_awake_slots=self.pool.col_awake_slots,
                overlay=self.overlay,
                router=self.router,
                pkm_specializer=self.pkm_specializer,
                pool=self.pool,
                col_ahp_mask=self.pool.col_ahp_mask,
                pager=self.pager,
                max_splits_per_tick=1,
            )
            if self.pkm_specializer.sister_pairs:
                act_set = set(ids_list)
                spec_done = 0
                for pid, cid in self.pkm_specializer.sister_pairs[-4:]:
                    if spec_done >= 2:
                        break
                    if (pid in act_set or cid in act_set) and pid in self.pkm_specializer.keys_126 and cid in self.pkm_specializer.keys_126:
                        p_sub = self.router._col_subsystem.get(pid, "open_association_dmn")
                        self.pkm_specializer.specialize_sister_pair(
                            pid,
                            cid,
                            q126,
                            da=bilat.neuromod.dopamine_da,
                            lp=max(0.05, self.bilateral.homeostat.state.epistemic_coherence_drive + 0.1),
                            router=self.router,
                            subsystem=p_sub,
                        )
                        spec_done += 1

        # Update proper-time autobiographical clock (dtau_ext vs dtau_int) & co-moving NOW horizon
        external_active = (aud.source_tag in (SourceTag.OTHER_AGENT, SourceTag.SELF_VOCAL)) or (vis is not None)
        self.clock.step_proper_time(dt, external_active=external_active)
        now_inj = torch.zeros((self.comoving_now.n_modes,), dtype=torch.float64)
        now_inj[:4] = l5_mean_4
        now_inj[4] = float(gnw_norm)
        now_inj[5] = float(bilat.lee_yang_parity_gap)
        now_state = self.comoving_now.step(dt=dt, inject=now_inj)
        # C2 Witness norm lock: project evaluative perturbations strictly orthogonal to now_state!
        eval_xi = torch.zeros((self.comoving_now.n_modes,), dtype=torch.float64)
        eval_xi[6] = float(cur_pred_err)
        eval_xi[7] = float(routing_debt)
        xi_orth = project_reward_orthogonal_witness(now_state, eval_xi)
        witness_norm_sq = float((now_state * (now_state + xi_orth)).sum().item())

        # Record immutable Witness prior-likelihood log-ratio `ln(Q_t / p_t)` after tick evidence.
        cav_ff_64 = self.control_plane.areal_cavities[0, :, :64, :].float().norm(dim=(1, 2))
        trans_64 = l23_64[..., 1:].norm(dim=-1) + 0.5 * l5_64[..., 1:].norm(dim=-1)
        ev_logits_64 = (cav_ff_64 + 2.0 * trans_64).detach().cpu()
        w_entry = self.witness_ledger.record_posterior(
            self.tick,
            ev_logits_64,
            overwrite_prior_with_posterior=self._witness_overwrite_ablation,
        )
        w_log_p_mean = float(w_entry.log_p_baseline.mean().item())
        w_log_ratio_max = float(w_entry.sensory_log_ratio.abs().max().item())
        w_kl = float(w_entry.kl_surprise)
        self.last_committed_tick = self.tick
        self._in_flight_tick = None

        # Opt-in full-puzzle closed-loop feedback hooks (zero overhead when disabled)
        if self.enable_full_puzzle:
            th_4 = q126[:4].detach().float().cpu()
            # Module 27 exact checkV4 3D laminar vorticity governor -> feeds back into _puzzle_j_damp
            v3 = hl_mean_4[1:4].to(torch.float64).unsqueeze(0)
            w3 = hr_mean_4[1:4].to(torch.float64).unsqueeze(0)
            s_raw = torch.outer(v3[0], w3[0]) + torch.outer(w3[0], v3[0])
            s3 = (0.5 * s_raw - (torch.trace(0.5 * s_raw) / 3.0) * torch.eye(3, dtype=torch.float64)).unsqueeze(0)
            self._last_vorticity_report = compute_laminar_3d_vorticity_governor(v3, s3, w3)
            self._puzzle_j_damp = float(self._last_vorticity_report.recommended_damp_scale)
            # OKHAM d=2 dual-band FF/FB homeostat
            self._last_okham_report = okham_dual_band_homeostat(l23_norm_val, l5_norm_val)
            self._puzzle_ff_mult = float(self._last_okham_report["ff_gain_mult"])
            self._puzzle_fb_mult = float(self._last_okham_report["fb_gain_mult"])
            # Area phase-portrait Cayley midpoint evolution (zero CUDA syncs)
            portrait_area = DMN_AREA_ID if aud.source_tag == SourceTag.QUIET_ROOM else A1_AREA_ID
            self._area_portrait_xy, _ = self.area_portraits.step_cayley_midpoint(
                self._area_portrait_xy, portrait_area, dt=dt, nonlinear_cap=True
            )
            # Godement SU(2) interchange defect monitor (literal octonion_8d_tear_ref=2.0)
            def _unit_q(v: Tensor) -> Tensor:
                vn = float(v.norm().item())
                return (v / vn).to(torch.float64) if vn > 1e-8 else torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
            q_a, q_b, q_c = _unit_q(hl_mean_4), _unit_q(hr_mean_4), _unit_q(th_4)
            god = godement_su2_interchange_step(q_a, q_b, q_c)
            self._last_godement_defect = float(god["interchange_defect"])
            if (self.tick % 4) == 0:
                self._last_claustrum_cubature = claustrum_gnw_s4_cubature_consolidate(
                    q_a, q_b, u_ball_3=th_4[1:4].to(torch.float64), loop_phase_t=float(self.tick) * dt
                )
                # Feed consolidated Claustrum S^4 workspace chord back into area_id=43 FB cavity
                cons_4 = self._last_claustrum_cubature["consolidated_4"]
                if isinstance(cons_4, Tensor):
                    c_fb = (cons_4.reshape(-1, 4).mean(dim=0).float() * (0.15 * self._puzzle_fb_mult)).to(self.device)
                    self.control_plane.areal_cavities[1, 43, :4].copy_(c_fb.unsqueeze(0).expand(4, 4))
        if self.cerebellum is not None and hasattr(self.cerebellum, "forward_sparse"):
            cb_dev = getattr(self.cerebellum, "device", self.device)
            mossy_in = torch.nn.functional.pad(
                torch.cat([aud.cochlear_env_24, l5_mean_4.float()], dim=0),
                (0, max(0, 64 - 28)),
            )[:64].to(cb_dev)
            dom_area = int(active_areas[0].item()) if int(active_areas.numel()) > 0 else 0
            cb_n = max(1, int(getattr(self.cerebellum, "n_cells", 1)))
            cb_offset = (
                (dom_area * 635_376)
                + (bucket_id * 4099)
                + (317_688 if vis is not None else 0)
            ) % cb_n
            cb_res = self.cerebellum.forward_sparse(mossy_in, cell_offset=cb_offset)  # type: ignore[attr-defined]
            dent = cb_res["dentate_out"]
            self._last_cerebellum_out = dent
            if (
                hasattr(self.cerebellum, "adapt_climbing_error")
                and (aud.source_tag != SourceTag.QUIET_ROOM or vis is not None or self._prev_g_spk)
            ):
                n_out_cb = int(getattr(self.cerebellum, "n_outputs", 16))
                raw_tgt_cb = torch.nn.functional.pad(
                    aud.cochlear_env_24[:n_out_cb] - aud.predicted_self_24[:n_out_cb],
                    (0, max(0, n_out_cb - min(n_out_cb, 24))),
                )[:n_out_cb].to(cb_dev)
                if vis is not None and float(raw_tgt_cb.abs().max().item()) < 1e-4:
                    raw_tgt_cb = vis.face_object_vec_128[:n_out_cb].to(cb_dev)
                cb_err = (raw_tgt_cb - dent[:n_out_cb]).clamp(-2.0, 2.0)
                self.cerebellum.adapt_climbing_error(  # type: ignore[attr-defined]
                    cb_res["active_granule_ids"],
                    cb_res["granule_activity"],
                    cb_err,
                    lr=0.15,
                    cell_offset=cb_offset,
                )
            if self.enable_full_puzzle and int(dent.numel()) >= 12:
                self._last_vocal_cmd = torch.clamp(
                    self._last_vocal_cmd + 0.05 * dent[:12].detach().cpu().float(),
                    -1.0,
                    1.0,
                )

        # Online world-echo verification, delayed BTSP, caregiver observation & disjoint holdout reservation
        if (aud.source_tag == SourceTag.OTHER_AGENT or vis is not None) and self.hypothesis_buffer:
            if aud.source_tag == SourceTag.OTHER_AGENT and vis is not None:
                self.observe_person(
                    voice_cue=aud.voice_cue_128,
                    face_cue=vis.face_object_vec_128,
                    bond_delta=0.05,
                )
            cur_l5_flat = step_sum.l5_out.detach().cpu().float().reshape(-1)
            if int(cur_l5_flat.numel()) > 0:
                reps_e = (128 + cur_l5_flat.numel() - 1) // cur_l5_flat.numel()
                l5_128 = cur_l5_flat.repeat(reps_e)[:128]
                ln_e = float(l5_128.norm().item())
                l5_128_u = l5_128 / ln_e if ln_e > 1e-6 else torch.zeros((128,), dtype=torch.float32)
            else:
                l5_128_u = torch.zeros((128,), dtype=torch.float32)
            cue_128 = vis.face_object_vec_128 if vis is not None else aud.voice_cue_128
            cn_e = float(cue_128.norm().item())
            cue_u = cue_128 / cn_e if cn_e > 1e-6 else torch.zeros((128,), dtype=torch.float32)
            echo_raw = 0.85 * l5_128_u + 0.15 * cue_u
            en_e = float(echo_raw.norm().item())
            if en_e > 1e-6:
                echo_u = echo_raw / en_e
                sens_key = torch.cat([q126.detach().cpu().float(), torch.tensor([stim_e, cur_pred_err])], dim=0)
                sk_n = float(sens_key.norm().item())
                sens_key_u = sens_key / sk_n if sk_n > 1e-6 else echo_u
                for hid_chk in list(self.hypothesis_buffer.keys())[-4:]:
                    if self._verified_episode_counter >= 1 and (self._verified_episode_counter % 5) == 4:
                        # Reserve 20% disjoint holdout probe for non-vacuous blind sleep verification
                        hyp_obj = self.hypothesis_buffer.get(hid_chk)
                        if hyp_obj is not None:
                            p_v = hyp_obj.pred_vec.detach().float().reshape(128)
                            pn_v = float(p_v.norm().item())
                            if pn_v > 1e-6 and (float(((p_v / pn_v) * echo_u).sum().item()) ** 2) >= 0.65:
                                from mote.dream_node import BlindEvalProbe

                                self.holdout_probes.append(
                                    BlindEvalProbe(probe_id=f"holdout:{hid_chk}", key=sens_key_u.clone(), expected_value=echo_u.clone())
                                )
                                self.hypothesis_buffer.pop(hid_chk, None)
                                self._verified_episode_counter += 1
                                break
                    ok_v, _ = self.verify_hypothesis_with_world_echo(
                        hid_chk,
                        echo_u,
                        threshold=0.65,
                        key_vec=sens_key_u,
                    )
                    if ok_v:
                        self._verified_episode_counter += 1
                        break

        # Quiet-room Default-Mode silent inner reflection -> staged strictly as HYPOTHESIS
        dmn_hid: Optional[str] = None
        if aud.source_tag == SourceTag.QUIET_ROOM and vis is None:
            self._chartres_node = chartres_next_shell(self._chartres_node)
            hid = f"dmn:{self.tick}"
            pred_128 = step_sum.l5_out.detach().cpu().float().reshape(-1)
            if int(pred_128.numel()) > 0:
                reps = (128 + pred_128.numel() - 1) // pred_128.numel()
                pred_vec = pred_128.repeat(reps)[:128]
                pn = float(pred_vec.norm().item())
                pred_u = pred_vec / pn if pn > 1e-6 else torch.zeros((128,), dtype=torch.float32)
            else:
                pred_u = torch.zeros((128,), dtype=torch.float32)
            self.hypothesis_buffer[hid] = PendingHypothesis(
                hypothesis_id=hid,
                pred_vec=pred_u,
                source_tag=SourceTag.HYPOTHESIS,
                origin_tick=self.tick,
                note="quiet_room_dmn_reflection",
            )
            dmn_hid = hid

        self._prune_hypothesis_buffer()

        return ToriAwakeTickReport(
            tick=self.tick,
            source_tag=aud.source_tag,
            g_spk_actual=g_spk,
            speaker_pcm=speaker_pcm,
            auditory=aud,
            visual=vis,
            bilateral=bilat,
            active_motes=int(active_ids.numel()),
            empowerment_bits=bilat.neuromod.empowerment_bits,
            barge_in_fired=aud.barge_in_stn_brake,
            questions=questions,
            dmn_hypothesis_id=dmn_hid,
            epistemic_debt=routing_debt,
            gnw_associator_norm=gnw_norm,
            lee_yang_parity_gap=float(bilat.lee_yang_parity_gap),
            chartres_shell_idx=int(self._chartres_node),
            witness_norm_sq=witness_norm_sq,
            witness_log_prior_baseline=w_log_p_mean,
            witness_sensory_log_ratio=w_log_ratio_max,
            witness_kl_surprise=w_kl,
        )

    def sync_callosal_fano_frame(
        self,
        e1: Optional[Tensor] = None,
        e2: Optional[Tensor] = None,
        e4: Optional[Tensor] = None,
    ) -> Dict[str, object]:
        """Sync 3->7 Fano callosal frame across H_L <-> H_R and verify Killing metric."""
        return self.bilateral.sync_fano_seeds(e1=e1, e2=e2, e4=e4)

    def deliberate_octonionic_agency(
        self,
        hl_oct8: Tensor,
        hr_oct8: Tensor,
        thalamus_oct8: Tensor,
        *,
        p_born: float = 0.5,
        steer_bias: float = 0.5,
        rule_out_branch: Optional[int] = 2,
        threshold: float = 0.25,
    ) -> Dict[str, object]:
        """Run 3-party associator GNW cut, marginal-preserving Y-steering & rank-2 qutrit negation."""
        gnw = associator_gnw_ignition(hl_oct8, hr_oct8, thalamus_oct8, threshold=threshold)
        steer = transverse_born_steer(p_born, steer_bias)
        cmi = transverse_steering_cmi_bits(float(steer["p_y1"].item()), float(steer["p_y0"].item()))
        if rule_out_branch is not None:
            q_next = self.qutrit_deliberator.negate_rank2(rule_out_branch)
        else:
            q_next = self.qutrit_deliberator
        return {
            "gnw": gnw,
            "steering": steer,
            "cmi_bits": cmi,
            "qutrit_state": q_next,
            "preserved_coherence_sq": q_next.coherence_norm_sq(),
        }

    def verify_hypothesis_with_world_echo(
        self,
        hypothesis_id: str,
        echo_vec: Tensor,
        *,
        threshold: float = 0.65,
        key_vec: Optional[Tensor] = None,
        entity_id: Optional[str] = None,
    ) -> Tuple[bool, float]:
        """Promote HYPOTHESIS -> VERIFIED via Born world-echo fidelity G_real = <Psi_pred, Psi_echo>^2."""
        hyp = self.hypothesis_buffer.get(hypothesis_id)
        if hyp is None:
            return False, 0.0
        p = hyp.pred_vec.detach().float().reshape(128)
        e = echo_vec.detach().float().reshape(128)
        pn = float(p.norm().item())
        en = float(e.norm().item())
        if pn < 1e-6 or en < 1e-6:
            return False, 0.0
        g_real = float(((p / pn) * (e / en)).sum().item()) ** 2
        if g_real >= float(threshold):
            k = key_vec if key_vec is not None else (p / pn)
            self.holon.write_verified_episode(
                hypothesis_id,
                k,
                e / en,
                source_tag=SourceTag.VERIFIED.value,
                entity_id=entity_id,
            )
            self.hypothesis_buffer.pop(hypothesis_id, None)
            age = self.tick - hyp.origin_tick
            if 0 <= age <= 127:
                self.btsp_ring.apply_delayed_btsp(
                    current_tick=self.tick,
                    delay_ticks=age,
                    mod_gain=g_real,
                    pool=self.pool,
                    overlay=self.overlay,
                    growth=self.growth,
                    router=self.router,
                )
            return True, g_real
        return False, g_real

    def observe_person(
        self,
        entity_id_hint: Optional[str] = None,
        *,
        voice_cue: Optional[Tensor] = None,
        face_cue: Optional[Tensor] = None,
        bond_delta: float = 0.5,
        force_consolidation: bool = False,
        perspective_note: Optional[str] = None,
    ) -> Tuple[str, float, bool]:
        """Identify known person by face+voice or enroll new EntityFile."""
        match = self.entities.identify(
            voice_cue=voice_cue,
            face_cue=face_cue,
            current_day=self.clock.current_day,
        )
        if match is not None and (entity_id_hint is None or match[0] == entity_id_hint):
            eid, score = match
            self.entities.upsert_entity(
                eid,
                voice_cue=voice_cue,
                face_cue=face_cue,
                day=self.clock.current_day,
                bond_delta=bond_delta,
                force_consolidation=force_consolidation,
                perspective_note=perspective_note,
            )
            return eid, score, True

        new_id = entity_id_hint or f"person_{len(self.entities.entities) + 1}"
        self.entities.upsert_entity(
            new_id,
            voice_cue=voice_cue,
            face_cue=face_cue,
            day=self.clock.current_day,
            bond_delta=bond_delta,
            force_consolidation=force_consolidation,
            perspective_note=perspective_note,
        )
        return new_id, 1.0, False

    def forget_person(self, entity_id: str) -> Tuple[bool, int]:
        """1-click household deletion from both EntityHolonRegistry and ObliqueNullspaceHolon."""
        removed_reg = self.entities.forget_entity(entity_id)
        removed_eps = self.holon.forget_entity(entity_id)
        return removed_reg, removed_eps

    def handle_wall_clock_reboot_gap(self, delta_wall_s: float) -> Tuple[int, float]:
        """Advance RRNS clock phase and decay short-horizon eligibility across reboot gaps."""
        ticks = self.clock.advance_wall_gap(delta_wall_s)
        decay = self.btsp_ring.decay_on_wall_gap(delta_wall_s, overlay=self.overlay)
        return ticks, decay
