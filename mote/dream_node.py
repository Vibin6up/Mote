# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Shadow NREM/REM sleep consolidator with disjoint blind external verification & 0.0-bit rollback."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor

from mote.cortical_plasticity import evaluate_polar_dual_gate, specorth_polar_fp16
from mote.holon_store import ObliqueNullspaceHolon
from mote.io_cradle import SourceTag
from mote.nf4 import FP16_MIN_NORMAL, pack_mote_taps_nf4_u32, unpack_mote_taps_nf4_u32
from mote.tori import PendingHypothesis, ToriMind


@dataclass(frozen=True)
class DreamReplayEpisode:
    episode_id: str
    key: Tensor
    value: Tensor
    source_tag: str = "VERIFIED"
    entity_id: Optional[str] = None


@dataclass(frozen=True)
class BlindEvalProbe:
    probe_id: str
    key: Tensor
    expected_value: Tensor


def _key_digest(vec: Tensor) -> str:
    q = torch.round(vec.detach().float().cpu().reshape(-1) * 10_000.0).to(torch.int64)
    return hashlib.sha256(q.numpy().tobytes()).hexdigest()


def assert_disjoint_splits(
    replay_episodes: Sequence[DreamReplayEpisode],
    blind_probes: Sequence[BlindEvalProbe],
) -> None:
    """Enforce strict ID and quantized-vector disjointness between replay and blind evaluation."""
    replay_ids: Set[str] = {ep.episode_id for ep in replay_episodes}
    probe_ids: Set[str] = {pr.probe_id for pr in blind_probes}
    id_overlap = replay_ids & probe_ids
    if id_overlap:
        raise ValueError(f"Disjointness violation: overlapping IDs {sorted(id_overlap)[:5]}.")

    replay_keys: Set[str] = {_key_digest(ep.key) for ep in replay_episodes}
    probe_keys: Set[str] = {_key_digest(pr.key) for pr in blind_probes}
    vec_overlap = replay_keys & probe_keys
    if vec_overlap:
        raise ValueError("Disjointness violation: overlapping quantized key vectors in replay vs blind eval.")


@dataclass(frozen=True)
class BlindEvalResult:
    passed: bool
    mean_cosine: float
    baseline_cosine: float
    finite_ok: bool
    scales_ok: bool
    reason: str


class BlindExternalEvaluator:
    """Independent read-only scoring harness outside the learner's write path (MISSION Principles 1-2)."""

    def __init__(
        self,
        *,
        min_pass_cosine: float = 0.0,
        max_regression_drop: float = 0.02,
    ) -> None:
        self.min_pass_cosine = float(min_pass_cosine)
        self.max_regression_drop = float(max_regression_drop)

    @staticmethod
    def _score_matrix_checked(mat: Tensor, probes: Sequence[BlindEvalProbe]) -> Tuple[float, int, bool]:
        if not probes or mat.numel() == 0 or not bool(torch.isfinite(mat).all().item()):
            return 0.0, 0, False
        scores: List[float] = []
        m = mat.detach().float().cpu()
        for pr in probes:
            k_raw = pr.key.detach().float().cpu().reshape(-1)
            e_raw = pr.expected_value.detach().float().cpu().reshape(-1)
            if not (bool(torch.isfinite(k_raw).all().item()) and bool(torch.isfinite(e_raw).all().item())):
                return float("nan"), 0, False
            kn = float(k_raw.norm().item())
            en = float(e_raw.norm().item())
            if kn < 1e-6 or en < 1e-6:
                continue
            pred = m @ (k_raw / kn)
            if not bool(torch.isfinite(pred).all().item()):
                return float("nan"), 0, False
            pn = float(pred.norm().item())
            if pn < 1e-6:
                scores.append(0.0)
            else:
                val = float(((pred / pn) * (e_raw / en)).sum().item())
                if not math.isfinite(val):
                    return float("nan"), 0, False
                scores.append(val)
        if not scores:
            return 0.0, 0, False
        mean_cos = sum(scores) / len(scores)
        return mean_cos, len(scores), math.isfinite(mean_cos)

    @classmethod
    def _score_matrix(cls, mat: Tensor, probes: Sequence[BlindEvalProbe]) -> float:
        mean_cos, _, ok = cls._score_matrix_checked(mat, probes)
        return mean_cos if ok else 0.0

    def evaluate(
        self,
        *,
        candidate_scales_fp16: Tensor,
        candidate_w_out_scale_fp16: Tensor,
        candidate_holon_matrix: Tensor,
        baseline_holon_matrix: Tensor,
        blind_probes: Sequence[BlindEvalProbe],
        candidate_nf4_taps_u32: Optional[Tensor] = None,
    ) -> BlindEvalResult:
        probes_finite = all(
            bool(torch.isfinite(pr.key).all().item()) and bool(torch.isfinite(pr.expected_value).all().item())
            for pr in blind_probes
        )
        finite_ok = bool(
            probes_finite
            and torch.isfinite(candidate_scales_fp16).all().item()
            and torch.isfinite(candidate_w_out_scale_fp16).all().item()
            and torch.isfinite(candidate_holon_matrix).all().item()
            and torch.isfinite(baseline_holon_matrix).all().item()
        )
        if not finite_ok:
            return BlindEvalResult(False, 0.0, 0.0, False, False, "non_finite_shadow_weights")

        scales_ok = (
            candidate_scales_fp16.numel() > 0
            and bool((candidate_scales_fp16.float() >= (FP16_MIN_NORMAL * 0.99)).all().item())
        )
        if not scales_ok:
            return BlindEvalResult(False, 0.0, 0.0, True, False, "scale_underflow_violation")

        base_cos, base_n, base_ok = self._score_matrix_checked(baseline_holon_matrix, blind_probes)
        cand_cos, cand_n, cand_ok = self._score_matrix_checked(candidate_holon_matrix, blind_probes)
        if (
            not blind_probes
            or cand_n == 0
            or base_n == 0
            or not base_ok
            or not cand_ok
            or not (math.isfinite(base_cos) and math.isfinite(cand_cos))
        ):
            return BlindEvalResult(False, 0.0, 0.0, True, True, "no_valid_blind_probes")

        if candidate_nf4_taps_u32 is None or candidate_nf4_taps_u32.numel() == 0:
            return BlindEvalResult(False, cand_cos, base_cos, True, True, "missing_cortical_nf4_taps")
        taps_lo = candidate_nf4_taps_u32.detach() & 0xFFFFFF
        if int(taps_lo.count_nonzero().item()) == 0:
            return BlindEvalResult(False, cand_cos, base_cos, True, True, "collapsed_cortical_nf4_taps")
        m_rows = min(int(taps_lo.shape[0]), int(candidate_scales_fp16.shape[0]))
        if m_rows <= 0:
            return BlindEvalResult(False, cand_cos, base_cos, True, True, "collapsed_cortical_nf4_taps")
        w_u = unpack_mote_taps_nf4_u32(taps_lo[:m_rows], candidate_scales_fp16.detach()[:m_rows])
        if (
            not bool(torch.isfinite(w_u).all().item())
            or float(w_u.float().std().item()) <= 1e-4
            or not bool((w_u > 1e-4).any().item())
        ):
            return BlindEvalResult(False, cand_cos, base_cos, True, True, "collapsed_cortical_nf4_taps")

        if cand_cos < self.min_pass_cosine:
            return BlindEvalResult(False, cand_cos, base_cos, True, True, "below_min_pass_cosine")
        if cand_cos < (base_cos - self.max_regression_drop):
            return BlindEvalResult(False, cand_cos, base_cos, True, True, "sibling_regression_detected")
        return BlindEvalResult(True, cand_cos, base_cos, True, True, "passed")


@dataclass
class SleepCycleReport:
    committed: bool
    merkle_root: str
    commit_or_rollback_ms: float
    eval_result: BlindEvalResult
    replayed_verified_count: int
    rejected_unverified_count: int
    rem_hypotheses_staged: int
    consolidated_slots: int
    downscale_factor: float
    polar_dual_gate: Optional[Dict[str, object]] = None


# Dedicated high page_id namespace for dream summary extents (NEVER collides with cold Mote page_id=0!).
DREAM_SUMMARY_PAGE_ID: int = 1 << 30


class ShadowDreamVerifierNode:
    """NREM / phasic-REM shadow consolidator promoting strictly via blind external verification."""

    def __init__(self, *, downscale_factor: float = 0.985, rem_topk: int = 2) -> None:
        self.downscale_factor = float(downscale_factor)
        self.rem_topk = int(rem_topk)

    def _clone_holon(self, src: ObliqueNullspaceHolon) -> ObliqueNullspaceHolon:
        cloned = ObliqueNullspaceHolon(dim=src.dim, ridge=src.ridge)
        cloned._keys = {k: v.clone() for k, v in src._keys.items()}
        cloned._values = {k: v.clone() for k, v in src._values.items()}
        cloned._entities = dict(src._entities)
        cloned._g_kk = src._g_kk.clone()
        cloned._g_vk = src._g_vk.clone()
        cloned._matrix = src._matrix.clone()
        return cloned

    def run_sleep_cycle(
        self,
        tori: ToriMind,
        *,
        replay_episodes: Sequence[DreamReplayEpisode],
        blind_probes: Sequence[BlindEvalProbe],
        evaluator: Optional[BlindExternalEvaluator] = None,
        inject_corrupt_dream: bool = False,
        seed: int = 2026,
        adapter_guard: Optional[object] = None,
        specorth_consolidate_delta: bool = False,
    ) -> SleepCycleReport:
        # 1. Enforce strict disjointness before touching any shadow buffer
        assert_disjoint_splits(replay_episodes, blind_probes)
        eval_harness = evaluator or BlindExternalEvaluator()

        # 2. Bounded O(K_awake) shadow staging via index_select (ZERO O(N_capacity) full-pool clones!)
        awake_slots_t = tori.pool.col_awake_slots
        valid_cids = ((awake_slots_t >= 0) & (awake_slots_t < tori.overlay.max_awake)).nonzero(as_tuple=False).reshape(-1)
        sub_taps = tori.pool.nf4_taps_u32.index_select(0, valid_cids)
        sub_scales = tori.pool.scales_fp16.index_select(0, valid_cids)
        sub_w_out = tori.pool.w_out_scale_fp16.index_select(0, valid_cids)
        shadow_holon = self._clone_holon(tori.holon)
        base_holon_mat = tori.holon._matrix.detach().clone()

        gen = torch.Generator(device=tori.device).manual_seed(seed)

        # 3. Vectorized NREM consolidation: ONLY touches dirty awake slots (zero unconditional 0.985^N erasure!)
        consolidated_slots = 0
        polar_dual_gate: Optional[Dict[str, object]] = None
        dirty_slots_committed: Optional[Tensor] = None
        new_residuals_committed: Optional[Tensor] = None
        if int(valid_cids.numel()) > 0:
            v_slots = awake_slots_t[valid_cids].long()
            dw_norms = tori.overlay.delta_w_bf16[v_slots].float().flatten(1).norm(dim=-1)
            dirty_mask = dw_norms > 1e-7
            dirty_idx = dirty_mask.nonzero(as_tuple=False).reshape(-1)
            dirty_slots = v_slots[dirty_mask]
            if int(dirty_idx.numel()) > 0:
                base = unpack_mote_taps_nf4_u32(sub_taps[dirty_idx], sub_scales[dirty_idx])
                delta = tori.overlay.delta_w_bf16[dirty_slots].float()
                if hasattr(tori.overlay, "quant_residual_bf16"):
                    delta = delta + tori.overlay.quant_residual_bf16[dirty_slots].float()
                if adapter_guard is not None and callable(adapter_guard):
                    delta, allow_batch = adapter_guard(base, delta)
                    if not allow_batch:
                        delta = torch.zeros_like(delta)
                warp_dirty = delta.view(-1, 8, 32, 6).abs().amax(dim=(2, 3)) > 1e-12
                if specorth_consolidate_delta and bool(warp_dirty.any().item()):
                    delta_2d = delta.reshape(-1, 6)
                    orig_norm = float(delta_2d.norm().item())
                    if orig_norm > 1e-12:
                        q_bf16, sp_info = specorth_polar_fp16(delta_2d, return_info=True, step_seed=seed)  # type: ignore[misc]
                        q_f = q_bf16.float()
                        q_norm = float(q_f.norm().item())
                        if math.isfinite(q_norm) and q_norm > 1e-12 and bool(torch.isfinite(q_f).all().item()):
                            gate_raw = evaluate_polar_dual_gate(q_bf16, delta_2d)
                            polar_dual_gate = {**gate_raw, "route": sp_info["route"]}  # type: ignore[index]
                            delta_orth = (q_f * (orig_norm / q_norm)).view_as(delta)
                            wd_mask = warp_dirty.view(-1, 8, 1, 1).expand(-1, 8, 32, 6).reshape_as(delta)
                            delta = torch.where(wd_mask, delta_orth, torch.zeros_like(delta))
                target_w = base + delta
                p_new, s_new = pack_mote_taps_nf4_u32(target_w, stochastic_round=True, generator=gen)
                # Preserve upper 8 bits (d_omega on v2_post_fp32 / v3_* tiles) during NREM sleep!
                old_row = sub_taps[dirty_idx].view(-1, 8, 32)
                new_row = p_new.view(-1, 8, 32)
                if getattr(tori.pool, "is_v2", False):
                    new_row = (new_row & 0xFFFFFF) | (old_row & ~0xFFFFFF)
                # Preserve untouched warps bit-identically (zero stochastic drift on zero-delta warps!).
                # Gentle Tononi downscaling strictly on dirty warps exceeding baseline scale (> 0.25)
                s_damped = torch.where(
                    warp_dirty & (s_new.float() > 0.25),
                    (s_new.float() * self.downscale_factor).clamp(min=0.25, max=65_504.0).to(torch.float16),
                    s_new,
                )
                committed_dirty_taps = torch.where(warp_dirty.unsqueeze(-1), new_row, old_row).view(-1, 256)
                committed_dirty_scales = torch.where(warp_dirty, s_damped, sub_scales[dirty_idx])
                sub_taps[dirty_idx] = committed_dirty_taps
                sub_scales[dirty_idx] = committed_dirty_scales
                if hasattr(tori.overlay, "quant_residual_bf16"):
                    recon = unpack_mote_taps_nf4_u32(committed_dirty_taps & 0xFFFFFF, committed_dirty_scales)
                    new_residuals_committed = (target_w - recon).clamp(-0.05, 0.05).to(torch.bfloat16)
                    dirty_slots_committed = dirty_slots
                consolidated_slots = int(dirty_idx.numel())

        # Replay strictly VERIFIED episodes into shadow Holon
        replayed_ok = 0
        rejected_unverified = 0
        verified_eps: List[DreamReplayEpisode] = []
        for ep in replay_episodes:
            if ep.source_tag != SourceTag.VERIFIED.value:
                rejected_unverified += 1
                continue
            shadow_holon.write_verified_episode(
                ep.episode_id,
                ep.key,
                ep.value,
                source_tag=SourceTag.VERIFIED.value,
                entity_id=ep.entity_id,
            )
            verified_eps.append(ep)
            replayed_ok += 1

        # Phasic-REM counterfactual recombinations staged strictly as HYPOTHESIS (never VERIFIED!)
        rem_candidates: List[PendingHypothesis] = []
        if len(verified_eps) >= 2 and self.rem_topk > 0:
            for i in range(min(self.rem_topk, len(verified_eps) - 1)):
                ea = verified_eps[i]
                eb = verified_eps[i + 1]
                recomb = 0.5 * (ea.value.detach().float().cpu() + eb.value.detach().float().cpu())
                rn = float(recomb.norm().item())
                recomb_u = recomb / rn if rn > 1e-6 else torch.zeros_like(recomb)
                rem_candidates.append(
                    PendingHypothesis(
                        hypothesis_id=f"rem:{tori.tick}:{i}",
                        pred_vec=recomb_u[:128],
                        source_tag=SourceTag.HYPOTHESIS,
                        origin_tick=tori.tick,
                        note=f"phasic_rem_recomb:{ea.episode_id}+{eb.episode_id}",
                    )
                )

        if int(valid_cids.numel()) > 0:
            eval_taps = sub_taps
            eval_scales = sub_scales
            eval_w_out = sub_w_out
        else:
            eval_cids = torch.arange(min(8, tori.pool.n_motes), device=tori.device, dtype=torch.long)
            eval_taps = tori.pool.nf4_taps_u32.index_select(0, eval_cids)
            eval_scales = tori.pool.scales_fp16.index_select(0, eval_cids)
            eval_w_out = tori.pool.w_out_scale_fp16.index_select(0, eval_cids)

        if inject_corrupt_dream:
            # Plant a regressing / corrupted shadow update to verify < 1 ms 0.0-bit rollback
            shadow_holon._matrix.mul_(-1.0)
            if int(sub_scales.numel()) > 0:
                sub_scales.zero_()
            eval_scales = torch.zeros((max(1, int(eval_scales.shape[0])), 8), dtype=torch.float16, device=tori.device)

        # 4. Stage 2 MiB aligned shadow extent with full-pool SHA-256 summary inside CoWMerkleCartridgeStore
        prev_awake = tori.store.awake_mode
        tori.store.awake_mode = False
        try:
            tori.store.begin_shadow_epoch()
            h_sum = hashlib.sha256()
            h_sum.update(valid_cids.detach().cpu().numpy().tobytes())
            h_sum.update(sub_taps.detach().cpu().numpy().tobytes())
            h_sum.update(sub_scales.detach().cpu().numpy().tobytes())
            h_sum.update(sub_w_out.detach().cpu().numpy().tobytes())
            h_sum.update(shadow_holon._matrix.detach().cpu().numpy().tobytes())
            header_bytes = (
                b"MOTE_DREAM_V2"
                + h_sum.digest()
                + shadow_holon._matrix[:8, :8].detach().cpu().numpy().tobytes()
            )
            tori.store.stage_dirty_extent(page_id=DREAM_SUMMARY_PAGE_ID, raw_payload=header_bytes)

            # 5. Independent blind external evaluation
            eval_res = eval_harness.evaluate(
                candidate_scales_fp16=eval_scales,
                candidate_w_out_scale_fp16=eval_w_out,
                candidate_holon_matrix=shadow_holon._matrix,
                baseline_holon_matrix=base_holon_mat,
                blind_probes=blind_probes,
                candidate_nf4_taps_u32=eval_taps,
            )

            # 6. Atomic commit OR < 1 ms exact 0.0-bit live rollback
            committed, merkle_root, elapsed_ms = tori.store.commit_shadow_epoch(
                external_gate_passed=eval_res.passed
            )
        finally:
            tori.store.awake_mode = prev_awake

        if not committed:
            return SleepCycleReport(
                committed=False,
                merkle_root=merkle_root,
                commit_or_rollback_ms=elapsed_ms,
                eval_result=eval_res,
                replayed_verified_count=replayed_ok,
                rejected_unverified_count=rejected_unverified,
                rem_hypotheses_staged=0,
                consolidated_slots=0,
                downscale_factor=self.downscale_factor,
                polar_dual_gate=polar_dual_gate,
            )

        # Promote O(K_awake) shadow buffers into live Tori state
        if int(valid_cids.numel()) > 0:
            tori.pool.nf4_taps_u32.index_copy_(0, valid_cids, sub_taps)
            tori.pool.scales_fp16.index_copy_(0, valid_cids, sub_scales)
            tori.pool.w_out_scale_fp16.index_copy_(0, valid_cids, sub_w_out)
        if dirty_slots_committed is not None and new_residuals_committed is not None and hasattr(tori.overlay, "quant_residual_bf16"):
            tori.overlay.quant_residual_bf16[dirty_slots_committed] = new_residuals_committed
        tori.overlay.delta_w_bf16.zero_()
        tori.overlay.elig_bf16.zero_()
        tori.holon = shadow_holon

        for hyp in rem_candidates:
            tori.hypothesis_buffer[hyp.hypothesis_id] = hyp
        if hasattr(tori, "_prune_hypothesis_buffer"):
            tori._prune_hypothesis_buffer()

        # Clear sleep_adenosine & synaptic_thirst via Schmitt-trigger NREM clearance
        hm = tori.bilateral.homeostat
        for _ in range(120):
            hm.step(dt=0.025, sleeping=True, nrem_epoch_finished=True)
            if hm.state.sleep_adenosine <= 0.20 and hm.state.synaptic_thirst <= 0.25:
                break

        # Spaced NREM bond consolidation on active entities
        for ef in tori.entities.entities.values():
            if ef.interaction_count > 0:
                tori.entities.upsert_entity(
                    ef.entity_id,
                    day=tori.clock.current_day,
                    bond_delta=0.25,
                    force_consolidation=True,
                )

        return SleepCycleReport(
            committed=True,
            merkle_root=merkle_root,
            commit_or_rollback_ms=elapsed_ms,
            eval_result=eval_res,
            replayed_verified_count=replayed_ok,
            rejected_unverified_count=rejected_unverified,
            rem_hypotheses_staged=len(rem_candidates),
            consolidated_slots=consolidated_slots,
            downscale_factor=self.downscale_factor,
            polar_dual_gate=polar_dual_gate,
        )
