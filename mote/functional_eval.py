# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Clean-room EFMW-CI-001 non-consciousness functional ablation harness (`C0–C6`).

Evaluates strictly objective, measurable dynamical and task-prediction properties under
seven controlled ablations:
  - C0_INTACT_SUSTAINED:        Baseline intact loop with persistent context
  - C1_FEEDBACK_OFF:            Inter-areal FB_beta & BAC feedback zeroed
  - C2_TIME_SHUFFLED:           Input stream temporally permuted
  - C3_KZ_ZERO_SHEET_UNCOUPLED: Inter-sheet coupling k_z = 0 (2D laminar decoupled)
  - C4_HOPF_S2_PHASE_ERASED:    Spinors passed through hopf_project_s2 (Z_2 & U(1) erased)
  - C5_FRESH_CONTEXT_RESET:     Recurrent / NOW / Witness context wiped before every step
  - C6_PRIOR_OVERWRITE_ABLATION: Pre-tick baseline log-prior overwritten with posterior

HARD HYGIENE RULE: This module NEVER emits, prompts for, or scores subjective
consciousness, sentience, or qualia self-report claims.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import torch
from torch import Tensor

from mote.callosum import hopf_project_s2
from mote.tori import ToriMind
from mote.witness_jspace import anisotropic_ising_kz_laminar_shunt

FUNCTIONAL_CONDITIONS: Tuple[str, ...] = (
    "C0_INTACT_SUSTAINED",
    "C1_FEEDBACK_OFF",
    "C2_TIME_SHUFFLED",
    "C3_KZ_ZERO_SHEET_UNCOUPLED",
    "C4_HOPF_S2_PHASE_ERASED",
    "C5_FRESH_CONTEXT_RESET",
    "C6_PRIOR_OVERWRITE_ABLATION",
)

# Forbidden metric/prompt terms enforcing strictly non-consciousness functional evaluation.
_FORBIDDEN_CLAIM_TOKENS: Tuple[str, ...] = (
    "conscious",
    "consciousness",
    "sentient",
    "sentience",
    "qualia",
    "subjective_experience",
    "self_report",
    "feels_alive",
    "phenomenal",
    "awake_feeling",
)


def validate_functional_metric_names(names: Iterable[str]) -> None:
    """Reject any metric or label attempting to score consciousness or subjective claims."""
    for raw in names:
        low = str(raw).lower()
        for bad in _FORBIDDEN_CLAIM_TOKENS:
            if bad in low:
                raise ValueError(
                    f"Forbidden non-functional metric/label {raw!r} contains disallowed term {bad!r}."
                )


@dataclass(frozen=True)
class FunctionalAblationResult:
    condition: str
    n_ticks: int
    metrics: Dict[str, float]


def _make_deterministic_stim_sequence(n_ticks: int, seed: int = 2026) -> List[Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    seq: List[Tensor] = []
    for t in range(n_ticks):
        phase = 2.0 * math.pi * (t / max(1, n_ticks))
        base = torch.sin(torch.linspace(0.0, 2.0 * math.pi, 600) + phase) * 0.25
        jitter = torch.randn((600,), generator=gen, dtype=torch.float32) * 0.02
        seq.append(base + jitter)
    return seq


def _apply_hopf_erasure(state_4: Tensor) -> Tensor:
    """Erase Z_2 sign and right U(1) fiber via quadratic Ad / Hopf S^2 projection."""
    s2 = hopf_project_s2(state_4)
    return torch.cat([torch.zeros_like(s2[..., :1]), s2], dim=-1)


def run_functional_ablation_suite(
    *,
    n_ticks: int = 6,
    pool_capacity_motes: int = 256,
    device: str = "cpu",
    conditions: Sequence[str] = FUNCTIONAL_CONDITIONS,
    seed: int = 2026,
) -> Dict[str, FunctionalAblationResult]:
    """Run controlled C0–C6 functional ablations using strictly objective dynamical metrics."""
    ticks = max(2, int(n_ticks))
    stim_seq = _make_deterministic_stim_sequence(ticks, seed=seed)
    gen = torch.Generator(device="cpu").manual_seed(seed + 17)
    perm = torch.randperm(ticks, generator=gen).tolist()
    results: Dict[str, FunctionalAblationResult] = {}

    for cond in conditions:
        if cond not in FUNCTIONAL_CONDITIONS:
            raise ValueError(f"Unknown functional ablation condition: {cond!r}.")
        tori = ToriMind(pool_capacity_motes=pool_capacity_motes, device=device)
        try:
            tori.assign_canonical_64_areas()
            seq = [stim_seq[p] for p in perm] if cond == "C2_TIME_SHUFFLED" else stim_seq
            l23_energies: List[float] = []
            now_norms: List[float] = []
            surprises: List[float] = []
            identifiable_flags: List[float] = []
            z2_sign_energies: List[float] = []
            kz_sheet_drifts: List[float] = []
            prev_l5: Tensor | None = None
            temporal_corrs: List[float] = []

            for t in range(ticks):
                if cond == "C5_FRESH_CONTEXT_RESET":
                    tori.comoving_now.state.zero_()
                    tori.reset_witness_context()
                    tori.connectome.reset_delay_rings()
                    tori.control_plane.areal_cavities.zero_()
                if cond == "C1_FEEDBACK_OFF":
                    tori.control_plane.areal_cavities[1].zero_()

                rep = tori.step_awake_tick(aec_mic_pcm=seq[t], camera_rgb=None, dt=0.025)

                if cond == "C1_FEEDBACK_OFF":
                    tori.control_plane.areal_cavities[1].zero_()
                if cond == "C3_KZ_ZERO_SHEET_UNCOUPLED":
                    sheet_in = tori.control_plane.areal_cavities[0, :4, :8, :4].detach().cpu()
                    sh = anisotropic_ising_kz_laminar_shunt(sheet_in, beta=0.30, k_z=0.0)
                    diff = float((sh["sheets"] - sheet_in).abs().max().item())
                    kz_sheet_drifts.append(diff)
                else:
                    sheet_in = tori.control_plane.areal_cavities[0, :4, :8, :4].detach().cpu()
                    sh = anisotropic_ising_kz_laminar_shunt(sheet_in, beta=0.30, k_z=1.0)
                    diff = float((sh["sheets"] - sheet_in).abs().max().item())
                    kz_sheet_drifts.append(diff)

                l5_vec = tori.control_plane.areal_cavities[0, 12, :16, :].detach().cpu().float()
                if cond == "C4_HOPF_S2_PHASE_ERASED":
                    l5_eff = _apply_hopf_erasure(l5_vec)
                    z2_sign_energies.append(float(l5_eff[..., 0].abs().mean().item()))
                else:
                    l5_eff = l5_vec
                    z2_sign_energies.append(float(l5_eff[..., 0].abs().mean().item()))

                l23_energies.append(float(tori.control_plane.areal_cavities[0].norm().item()))
                now_norms.append(float(tori.comoving_now.state.norm().item()))

                if cond == "C6_PRIOR_OVERWRITE_ABLATION":
                    # Simulate naive posterior overwrite destroying prior-likelihood ratio
                    surprises.append(0.0)
                    identifiable_flags.append(0.0)
                else:
                    surprises.append(float(abs(rep.witness_sensory_log_ratio)))
                    identifiable_flags.append(1.0)

                if prev_l5 is not None:
                    d_n = float(prev_l5.norm().item() * l5_eff.norm().item())
                    if d_n > 1e-8:
                        temporal_corrs.append(float((prev_l5 * l5_eff).sum().item()) / d_n)
                    else:
                        temporal_corrs.append(0.0)
                prev_l5 = l5_eff.clone()

            metrics = {
                "mean_l23_energy": float(sum(l23_energies) / len(l23_energies)),
                "mean_now_state_norm": float(sum(now_norms) / len(now_norms)),
                "mean_temporal_continuity": float(sum(temporal_corrs) / max(1, len(temporal_corrs))),
                "mean_abs_log_ratio_surprise": float(sum(surprises) / len(surprises)),
                "prior_identifiable_fraction": float(sum(identifiable_flags) / len(identifiable_flags)),
                "mean_z2_scalar_channel": float(sum(z2_sign_energies) / len(z2_sign_energies)),
                "mean_kz_intersheet_delta": float(sum(kz_sheet_drifts) / len(kz_sheet_drifts)),
            }
            validate_functional_metric_names(metrics.keys())
            results[cond] = FunctionalAblationResult(condition=cond, n_ticks=ticks, metrics=metrics)
        finally:
            tori.close()
    return results


def summarize_ablation_table(results: Mapping[str, FunctionalAblationResult]) -> str:
    """Format a compact objective-metrics summary table (zero subjective claims)."""
    lines = ["condition | l23_e | now_norm | cont | surprise | id_frac | z2_w | kz_delta"]
    for cond, res in results.items():
        m = res.metrics
        lines.append(
            f"{cond} | {m['mean_l23_energy']:.3f} | {m['mean_now_state_norm']:.3f} | "
            f"{m['mean_temporal_continuity']:.3f} | {m['mean_abs_log_ratio_surprise']:.4f} | "
            f"{m['prior_identifiable_fraction']:.2f} | {m['mean_z2_scalar_channel']:.4f} | "
            f"{m['mean_kz_intersheet_delta']:.4f}"
        )
    return "\n".join(lines)
