# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Shadow NREM/REM sleep consolidator with disjoint blind external verification & 0.0-bit rollback."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor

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
    def _score_matrix(mat: Tensor, probes: Sequence[BlindEvalProbe]) -> float:
        if not probes:
            return 1.0
        scores: List[float] = []
        m = mat.detach().float().cpu()
        for pr in probes:
            k = pr.key.detach().float().cpu().reshape(-1)
            kn = float(k.norm().item())
            exp_v = pr.expected_value.detach().float().cpu().reshape(-1)
            en = float(exp_v.norm().item())
            if kn < 1e-6 or en < 1e-6:
                continue
            pred = m @ (k / kn)
            pn = float(pred.norm().item())
            if pn < 1e-6:
                scores.append(0.0)
            else:
                scores.append(float(((pred / pn) * (exp_v / en)).sum().item()))
        return sum(scores) / len(scores) if scores else 0.0

    def evaluate(
        self,
        *,
        candidate_scales_fp16: Tensor,
        candidate_w_out_scale_fp16: Tensor,
        candidate_holon_matrix: Tensor,
        baseline_holon_matrix: Tensor,
        blind_probes: Sequence[BlindEvalProbe],
    ) -> BlindEvalResult:
        finite_ok = bool(
            torch.isfinite(candidate_scales_fp16).all().item()
            and torch.isfinite(candidate_w_out_scale_fp16).all().item()
            and torch.isfinite(candidate_holon_matrix).all().item()
        )
        if not finite_ok:
            return BlindEvalResult(False, 0.0, 0.0, False, False, "non_finite_shadow_weights")

        scales_ok = bool((candidate_scales_fp16.float() >= (FP16_MIN_NORMAL * 0.99)).all().item())
        if not scales_ok:
            return BlindEvalResult(False, 0.0, 0.0, True, False, "scale_underflow_violation")

        base_cos = self._score_matrix(baseline_holon_matrix, blind_probes)
        cand_cos = self._score_matrix(candidate_holon_matrix, blind_probes)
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
    ) -> SleepCycleReport:
        # 1. Enforce strict disjointness before touching any shadow buffer
        assert_disjoint_splits(replay_episodes, blind_probes)
        eval_harness = evaluator or BlindExternalEvaluator()

        # 2. Clone live state into isolated shadow buffers (zero live mutations yet!)
        shadow_taps = tori.pool.nf4_taps_u32.clone()
        shadow_scales = tori.pool.scales_fp16.clone()
        shadow_w_out = tori.pool.w_out_scale_fp16.clone()
        shadow_holon = self._clone_holon(tori.holon)
        base_holon_mat = tori.holon._matrix.detach().clone()

        gen = torch.Generator(device=tori.device).manual_seed(seed)

        # 3. Vectorized NREM consolidation: ONLY touches awake/dirty slots (zero O(n_motes) .item() loops!)
        awake_slots_t = tori.pool.col_awake_slots
        valid_cids = ((awake_slots_t >= 0) & (awake_slots_t < tori.overlay.max_awake)).nonzero(as_tuple=False).reshape(-1)
        consolidated_slots = 0
        if int(valid_cids.numel()) > 0:
            v_slots = awake_slots_t[valid_cids].long()
            dw_norms = tori.overlay.delta_w_bf16[v_slots].float().flatten(1).norm(dim=-1)
            dirty_mask = dw_norms > 1e-7
            dirty_cids = valid_cids[dirty_mask]
            dirty_slots = v_slots[dirty_mask]
            if int(dirty_cids.numel()) > 0:
                base = unpack_mote_taps_nf4_u32(shadow_taps[dirty_cids], shadow_scales[dirty_cids])
                delta = tori.overlay.delta_w_bf16[dirty_slots].float()
                if adapter_guard is not None and callable(adapter_guard):
                    delta, allow_batch = adapter_guard(base, delta)
                    if not allow_batch:
                        delta = torch.zeros_like(delta)
                p_new, s_new = pack_mote_taps_nf4_u32(base + delta, stochastic_round=True, generator=gen)
                # Preserve upper 8 bits (d_omega on v2_post_fp32 / v3_* tiles) during NREM sleep!
                old_row = shadow_taps[dirty_cids].view(-1, 8, 32)
                new_row = p_new.view(-1, 8, 32)
                if getattr(tori.pool, "is_v2", False):
                    new_row = (new_row & 0xFFFFFF) | (old_row & ~0xFFFFFF)
                # Preserve untouched warps bit-identically (zero stochastic drift on zero-delta warps!).
                warp_dirty = delta.view(-1, 8, 32, 6).abs().amax(dim=(2, 3)) > 1e-12
                shadow_taps[dirty_cids] = torch.where(
                    warp_dirty.unsqueeze(-1),
                    new_row,
                    old_row,
                ).view(-1, 256)
                shadow_scales[dirty_cids] = torch.where(warp_dirty, s_new, shadow_scales[dirty_cids])
                consolidated_slots = int(dirty_cids.numel())
            # Gentle Turrigiano NREM downscaling strictly on active/awake columns (preserves quiescent columns!).
            shadow_scales[valid_cids] = torch.clamp(
                shadow_scales[valid_cids].float() * self.downscale_factor, min=FP16_MIN_NORMAL
            ).to(torch.float16)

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

        if inject_corrupt_dream:
            # Plant a regressing / corrupted shadow update to verify < 1 ms 0.0-bit rollback
            shadow_holon._matrix.mul_(-1.0)
            shadow_scales.zero_()

        # 4. Stage 2 MiB aligned shadow extent inside CoWMerkleCartridgeStore
        prev_awake = tori.store.awake_mode
        tori.store.awake_mode = False
        try:
            tori.store.begin_shadow_epoch()
            header_bytes = (
                shadow_scales[: min(64, shadow_scales.shape[0])].detach().cpu().numpy().tobytes()
                + shadow_holon._matrix[:8, :8].detach().cpu().numpy().tobytes()
            )
            tori.store.stage_dirty_extent(page_id=DREAM_SUMMARY_PAGE_ID, raw_payload=header_bytes)

            # 5. Independent blind external evaluation
            eval_res = eval_harness.evaluate(
                candidate_scales_fp16=shadow_scales,
                candidate_w_out_scale_fp16=shadow_w_out,
                candidate_holon_matrix=shadow_holon._matrix,
                baseline_holon_matrix=base_holon_mat,
                blind_probes=blind_probes,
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
            )

        # Promote shadow buffers into live Tori state
        tori.pool.nf4_taps_u32.copy_(shadow_taps)
        tori.pool.scales_fp16.copy_(shadow_scales)
        tori.pool.w_out_scale_fp16.copy_(shadow_w_out)
        tori.overlay.delta_w_bf16.zero_()
        tori.overlay.elig_bf16.zero_()
        tori.holon = shadow_holon

        for hyp in rem_candidates:
            tori.hypothesis_buffer[hyp.hypothesis_id] = hyp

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
        )
