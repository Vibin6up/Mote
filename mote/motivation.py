# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Tori's allostatic multi-drive motivator, frontier-gated LP, empowerment & patience homeostat.

Grounded mathematical regulation only (zero claims of consciousness or subjective qualia):
  - Keramati & Gutkin (2014) convex multi-drive potential + Sterling (2012) allostatic lookahead
  - Per-area frontier-gated Learning Progress (anti-self-sabotage / anti-context-switch exploit)
  - Wilson et al. (2019) Goldilocks ~85% competence envelope (ZPD)
  - Klyubin / Salge sensorimotor empowerment I(A; S' | S) over 12-DOF vocal + 2-DOF SC gaze
  - Schmitt-trigger sleep hysteresis + physical metabolic/thermal throttle (zero 20 Hz chatter)
  - Conversational reciprocity, exponential anti-pester backoff & Kuhl social plasticity gate
  - Anchor-locked epistemic coherence reward (fixes Ostrich gaze-aversion bug)
  - PKM-bucket habituation / Sokolov dishabituation & dt-scaled astrocyte futility / overwhelm shield
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from torch import Tensor

from mote.nf4 import affine_shift_stretch_commutator
from mote.pkm_router import compute_astra_future_obligation_debt


def goldilocks_zpd_weight(err_norm: float, e_star: float = 0.1587) -> float:
    """Wilson et al. (2019) ~85% Rule competence-zone envelope peaking at e_star."""
    e = max(0.0, min(1.0, float(err_norm)))
    if e <= 1e-6 or e >= 1.0 - 1e-6:
        return 0.0
    p = (1.0 - e_star) / e_star
    val = (e / e_star) * (((1.0 - e) / (1.0 - e_star)) ** p)
    return max(0.0, min(1.0, float(val)))


def compute_empowerment_bits(
    jacobian_s_a: Tensor,
    residual_var: float = 0.05,
    action_cov_diag: float = 1.0,
) -> float:
    """Gaussian channel-capacity empowerment I(A; S' | S) over (12-DOF vocal + 2-DOF SC gaze)."""
    j = jacobian_s_a.detach().float()
    if j.dim() != 2 or j.numel() == 0:
        return 0.0
    n_act = j.shape[1]
    noise = max(1e-6, float(residual_var))
    gram = (j.T @ j) * (float(action_cov_diag) / noise)
    eye = torch.eye(n_act, device=j.device, dtype=torch.float32)
    sign, logdet = torch.linalg.slogdet(eye + gram)
    if float(sign.item()) <= 0.0:
        return 0.0
    # Convert nats -> true Shannon bits (1 / ln 2)
    return max(0.0, (0.5 / math.log(2.0)) * float(logdet.item()))


@dataclass
class InternalMotivatorState:
    """Interoceptive, allostatic, epistemic & social drives (strictly mathematical regulators)."""

    # Physical / metabolic interoceptive drives
    energy_hunger: float = 0.20          # NVML/RAPL power budget & awake-Mote metabolic load
    synaptic_thirst: float = 0.15        # BF16 fast-weight saturation / glymphatic clearance need
    body_temp_c: float = 42.0            # Filtered GPU/CPU die temperature (comfort <= 68 C)
    temp_target_c: float = 52.0          # Nominal active comfort target
    temp_deadband_hi_c: float = 68.0     # Smooth thermal ramp above 68 C -> 86 C
    temp_critical_c: float = 86.0
    sleep_adenosine: float = 0.10        # Borbely Process S + C consolidated sleep pressure

    # Epistemic & social exploration drives
    curiosity_appetite: float = 0.35
    social_affiliation_drive: float = 0.20
    epistemic_coherence_drive: float = 0.0
    epistemic_debt_v: float = 0.0

    # Per-area (64 areas) anti-farming competence progress & anchor-locked Sigma EMAs
    err_ema_fast_area: List[float] = field(default_factory=lambda: [0.0] * 64)
    err_ema_slow_area: List[float] = field(default_factory=lambda: [0.0] * 64)
    competence_frontier_area: List[float] = field(default_factory=lambda: [1.0] * 64)
    sigma_ema_fast_area: List[float] = field(default_factory=lambda: [0.0] * 64)
    sigma_ema_slow_area: List[float] = field(default_factory=lambda: [0.0] * 64)
    area_seen_mask: int = 0
    last_area_idx: int = -1

    # PKM-bucket sensory habituation (Ulanovsky SSA) with elapsed-time dishabituation timestamps
    bucket_habituation: Dict[int, float] = field(default_factory=dict)
    bucket_last_time_s: Dict[int, float] = field(default_factory=dict)
    total_elapsed_s: float = 0.0
    drive_vel_ema: Dict[str, float] = field(default_factory=dict)

    # Astrocyte futility (dt-scaled tau ~= 12 s) & neuromodulators
    futility_astro: float = 0.0
    serotonin_5ht: float = 0.70
    norepinephrine_ne: float = 0.25

    # Conversational turn-taking & exponential anti-pester backoff
    unanswered_solicitations: int = 0
    social_cooldown_s: float = 0.0
    quiet_room_elapsed_s: float = 0.0
    time_since_human_turn_s: float = 10.0

    # Schmitt-trigger hysteresis latches
    in_sleep_consolidate: bool = False
    in_metabolic_throttle: bool = False

    # Allostatic derivative tracking
    prev_drives: Dict[str, float] = field(default_factory=dict)
    last_drive_potential: float = 0.0
    drive_weights: Dict[str, float] = field(
        default_factory=lambda: {
            "hunger": 1.0,
            "thirst": 1.0,
            "thermal": 0.95,
            "sleep": 0.85,
            "curiosity": 0.75,
            "social": 0.45,
        }
    )

    def thermal_discomfort(self) -> float:
        """0.0 inside comfort band [<= 68 C], ramping smoothly to 1.0 at 86 C."""
        t = float(self.body_temp_c)
        if t <= self.temp_deadband_hi_c:
            return 0.0
        span = max(1.0, self.temp_critical_c - self.temp_deadband_hi_c)
        return min(1.0, (t - self.temp_deadband_hi_c) / span)

    def allostatic_drive_potential(self, dt: float = 0.025, tau_allo_s: float = 2.0) -> float:
        """Sterling (2012) predictive allostatic Keramati-Gutkin potential (NO raw sigma_bilat!)."""
        cur = {
            "hunger": self.energy_hunger,
            "thirst": self.synaptic_thirst,
            "thermal": self.thermal_discomfort(),
            "sleep": self.sleep_adenosine,
            "curiosity": self.curiosity_appetite,
            "social": self.social_affiliation_drive,
        }
        acc = 0.0
        safe_dt = max(1e-4, float(dt))
        for name, val in cur.items():
            prev = self.prev_drives.get(name, val)
            raw_deriv = (val - prev) / safe_dt
            sm_deriv = 0.8 * self.drive_vel_ema.get(name, 0.0) + 0.2 * raw_deriv
            self.drive_vel_ema[name] = sm_deriv
            # Bounded lookahead projection for smooth predictive regulation
            proj = max(0.0, min(1.0, val + max(-0.25, min(0.25, tau_allo_s * sm_deriv))))
            acc += self.drive_weights.get(name, 1.0) * (proj ** 4)
        self.prev_drives = cur
        return 2.0 * math.sqrt(acc)


@dataclass(frozen=True)
class NeuromodulatorOutput:
    dopamine_da: float
    norepinephrine_ne: float
    acetylcholine_ach: float
    serotonin_5ht: float
    oxytocin_oxt: float
    beta_inv_temp: float
    homeostatic_rpe: float
    learning_progress: float
    empowerment_bits: float
    epistemic_resolution_rpe: float
    social_plasticity_gate: float
    habituation_orient_gain: float
    overwhelm_pv_boost: float
    drive_potential: float
    loop_break_triggered: bool
    loop_break_area_idx: int
    recommended_mode: str  # "LOGIC", "CREATIVE_EXPLORE", "REST_CONSOLIDATE", or "METABOLIC_THROTTLE"
    k_active_budget: int
    can_solicit_social: bool
    epistemic_debt: float = 0.0
    epistemic_coherence_drive: float = 0.0


class ToriMotivationalHomeostat:
    """Upgraded allostatic homeostat preventing reward hacking, pestering & sleep chatter."""

    def __init__(
        self,
        state: InternalMotivatorState | None = None,
        *,
        alpha_lp: float = 1.6,
        alpha_emp: float = 0.25,
        kappa_sigma_resolve: float = 0.8,
        reg_penalty_lambda: float = 0.35,
        futility_threshold: float = 0.85,
        tau_astro_s: float = 12.0,
        tau_lp_fast_s: float = 2.0,
        tau_lp_slow_s: float = 15.0,
        tau_hab_s: float = 120.0,
        overwhelm_threshold: float = 0.70,
        kappa_debt: float = 0.40,
    ) -> None:
        self.state = state or InternalMotivatorState()
        self.alpha_lp = float(alpha_lp)
        self.alpha_emp = float(alpha_emp)
        self.kappa_sigma_resolve = float(kappa_sigma_resolve)
        self.reg_penalty_lambda = float(reg_penalty_lambda)
        self.futility_threshold = float(futility_threshold)
        self.tau_astro_s = float(tau_astro_s)
        self.tau_lp_fast_s = float(tau_lp_fast_s)
        self.tau_lp_slow_s = float(tau_lp_slow_s)
        self.tau_hab_s = float(tau_hab_s)
        self.overwhelm_threshold = float(overwhelm_threshold)
        self.kappa_debt = float(kappa_debt)
        self.state.last_drive_potential = self.state.allostatic_drive_potential()
        self.loop_breaks_total: int = 0

    def register_unanswered_solicitation(self) -> float:
        """Apply exponential anti-pester backoff (15 s -> 30 s -> 60 s ... -> 16 min max)."""
        st = self.state
        st.unanswered_solicitations += 1
        k = min(st.unanswered_solicitations - 1, 6)
        backoff_s = 15.0 * (2 ** k)
        st.social_cooldown_s = backoff_s
        return backoff_s

    def step(
        self,
        *,
        dt: float = 0.025,
        area_idx: int = 0,
        bucket_id: Optional[int] = None,
        pred_error: float = 0.0,
        stim_energy: float = 1.0,
        sigma_bilat: float = 0.0,
        action_made_progress: bool = True,
        awake_bf16_utilization: float = 0.0,
        atp_burn_rate: float = 0.02,
        env_temp_c: float | None = None,
        fed_amount: float = 0.0,
        quenched_amount: float = 0.0,
        social_interaction: float = 0.0,
        human_speaking: bool = False,
        entity_verified: bool = False,
        sleeping: bool = False,
        unconsolidated_load: float = 0.0,
        nrem_epoch_finished: bool = False,
        vocal_gaze_jacobian: Optional[Tensor] = None,
        residual_var: float = 0.05,
        candidate_probs: Optional[Tensor | Sequence[float]] = None,
        lazy_collapse_skip: bool = False,
    ) -> NeuromodulatorOutput:
        st = self.state
        a = int(area_idx) & 63
        safe_dt = max(1e-4, float(dt))
        prev_d = st.last_drive_potential

        # 1. Metabolic & interoceptive drives
        if sleeping:
            st.sleep_adenosine = max(0.0, st.sleep_adenosine - 0.02 * safe_dt * 40.0)
            st.synaptic_thirst = max(0.0, st.synaptic_thirst - 0.03 * safe_dt * 40.0)
            st.energy_hunger = min(1.0, st.energy_hunger + 0.0005 * atp_burn_rate)
        else:
            st.energy_hunger = max(0.0, min(1.0, st.energy_hunger + safe_dt * 0.04 * atp_burn_rate - fed_amount))
            thirst_inc = safe_dt * 0.02 * (0.2 + max(0.0, awake_bf16_utilization))
            st.synaptic_thirst = max(0.0, min(1.0, st.synaptic_thirst + thirst_inc - quenched_amount))
            st.sleep_adenosine = max(
                0.0,
                min(1.0, st.sleep_adenosine + safe_dt * 0.015 * (0.5 + max(0.0, unconsolidated_load))),
            )

        if env_temp_c is not None:
            alpha_t = 1.0 - math.exp(-safe_dt / 15.0)
            st.body_temp_c += alpha_t * (float(env_temp_c) - st.body_temp_c)

        # 2. Per-area frontier-gated Learning Progress + Goldilocks ~85% ZPD envelope
        alpha_f = 1.0 - math.exp(-safe_dt / self.tau_lp_fast_s)
        alpha_s = 1.0 - math.exp(-safe_dt / self.tau_lp_slow_s)
        safe_pred = float(pred_error) if math.isfinite(float(pred_error)) else 0.0
        safe_sig = float(sigma_bilat) if math.isfinite(float(sigma_bilat)) else 0.0
        safe_stim_init = float(stim_energy) if math.isfinite(float(stim_energy)) else 0.0
        e_norm = max(0.0, min(1.0, safe_pred))
        st.total_elapsed_s += safe_dt
        # Warm-start area EMAs on first active sensory visit (prevents silent-tick 1.8 h lockout!).
        active_sense = (safe_stim_init > 1e-3) and (e_norm > 1e-3)
        if active_sense and ((st.area_seen_mask >> a) & 1) == 0:
            st.area_seen_mask |= 1 << a
            st.err_ema_fast_area[a] = e_norm
            st.err_ema_slow_area[a] = e_norm
            st.competence_frontier_area[a] = max(e_norm, 0.15)
            st.sigma_ema_fast_area[a] = max(0.0, safe_sig)
            st.sigma_ema_slow_area[a] = max(0.0, safe_sig)
        e_f = (1.0 - alpha_f) * st.err_ema_fast_area[a] + alpha_f * e_norm
        if not sleeping:
            e_s = (1.0 - alpha_s) * st.err_ema_slow_area[a] + alpha_s * e_norm
            st.err_ema_fast_area[a] = e_f
            st.err_ema_slow_area[a] = e_s
        else:
            e_s = st.err_ema_slow_area[a]

        frontier = st.competence_frontier_area[a]
        # Positive LP strictly requires improving BELOW the consolidated competence frontier!
        raw_gain = max(0.0, min(e_s, frontier) - e_f)
        reg_pen = self.reg_penalty_lambda * max(0.0, e_f - e_s)
        lp_clean = raw_gain - reg_pen
        w_zpd = goldilocks_zpd_weight(e_s)
        lp_reward = self.alpha_lp * w_zpd * lp_clean
        # Slowly relax frontier upward only at forgetting rate; ratchet down only on active input!
        if not sleeping:
            if active_sense:
                st.competence_frontier_area[a] = min(frontier, e_s) + 1e-4 * safe_dt * (1.0 - frontier)
            else:
                st.competence_frontier_area[a] = frontier + 1e-4 * safe_dt * (1.0 - frontier)

        if lp_clean > 1e-3:
            st.curiosity_appetite = max(0.0, st.curiosity_appetite - 0.12 * lp_clean)
        elif not sleeping:
            st.curiosity_appetite = min(1.0, st.curiosity_appetite + 0.008 * safe_dt * 40.0)

        # 3. Sensorimotor empowerment I(A; S' | S)
        emp_bits = (
            compute_empowerment_bits(vocal_gaze_jacobian, residual_var=residual_var)
            if vocal_gaze_jacobian is not None
            else 0.0
        )

        # 4. Anchor-locked epistemic coherence resolution (NEVER rewards averting gaze!)
        if not sleeping:
            sig_f = (1.0 - alpha_f) * st.sigma_ema_fast_area[a] + alpha_f * max(0.0, safe_sig)
            sig_s = (1.0 - alpha_s) * st.sigma_ema_slow_area[a] + alpha_s * max(0.0, safe_sig)
            st.sigma_ema_fast_area[a] = sig_f
            st.sigma_ema_slow_area[a] = sig_s
            same_anchor = (a == st.last_area_idx) and (stim_energy > 1e-3)
            epist_res_rpe = (
                self.kappa_sigma_resolve * max(0.0, sig_s - sig_f)
                if same_anchor
                else 0.0
            )
            st.epistemic_coherence_drive = max(0.0, min(1.0, safe_sig * 2.0))
            st.last_area_idx = a
        else:
            epist_res_rpe = 0.0

        # 5. PKM-bucket sensory habituation (SSA) + elapsed-time dishabituation (LRU-capped at 4096)
        orient_gain = 1.0
        if bucket_id is not None:
            bid = int(bucket_id)
            h_prev = st.bucket_habituation.get(bid, 0.0)
            last_t = st.bucket_last_time_s.get(bid, st.total_elapsed_s)
            elapsed_b = max(safe_dt, st.total_elapsed_s - last_t)
            decay_h = math.exp(-elapsed_b / self.tau_hab_s)
            h_new = min(1.0, h_prev * decay_h + safe_dt * 0.15)
            st.bucket_habituation[bid] = h_new
            st.bucket_last_time_s[bid] = st.total_elapsed_s
            if len(st.bucket_habituation) > 4_096:
                oldest = min(st.bucket_last_time_s, key=st.bucket_last_time_s.get)  # type: ignore[arg-type]
                st.bucket_habituation.pop(oldest, None)
                st.bucket_last_time_s.pop(oldest, None)
            surprise_sig = 1.0 / (1.0 + math.exp(-(e_norm - 0.5) * 6.0))
            orient_gain = max(0.2, min(1.2, (1.0 - 0.8 * h_new) + 0.8 * surprise_sig))

        # 6. Social reciprocity, exponential backoff & Kuhl contingent plasticity gate
        if human_speaking or social_interaction > 0.0:
            st.time_since_human_turn_s = 0.0
            st.quiet_room_elapsed_s = 0.0
            st.unanswered_solicitations = 0
            st.social_cooldown_s = max(0.0, st.social_cooldown_s - safe_dt)
            if social_interaction > 0.0 or human_speaking:
                drain = (0.16 * max(0.0, float(social_interaction)) + (0.04 if human_speaking else 0.0)) * safe_dt
                st.social_affiliation_drive = max(0.0, st.social_affiliation_drive - drain)
        else:
            st.time_since_human_turn_s += safe_dt
            st.quiet_room_elapsed_s += safe_dt
            st.social_cooldown_s = max(0.0, st.social_cooldown_s - safe_dt)
            if not sleeping and st.social_cooldown_s <= 0.0:
                st.social_affiliation_drive = min(1.0, st.social_affiliation_drive + 0.002 * safe_dt * 40.0)

        turn_contingent = math.exp(-st.time_since_human_turn_s / 3.0)
        social_plast_gate = turn_contingent * (1.0 if entity_verified else 0.25)
        can_solicit = (not human_speaking) and (st.social_cooldown_s <= 0.0) and (not st.in_sleep_consolidate)

        # 7. dt-scaled astrocyte futility (tau ~= 12 s -> never aborts a 300 ms syllable!)
        loop_break = False
        rate_up = safe_dt / max(0.5, self.tau_astro_s / 3.0)
        rate_dn = safe_dt / max(0.5, self.tau_astro_s / 2.0)
        if not sleeping and not action_made_progress:
            st.futility_astro = min(1.5, st.futility_astro + rate_up)
            st.serotonin_5ht = max(0.05, st.serotonin_5ht - 0.25 * rate_up)
            st.norepinephrine_ne = min(1.0, st.norepinephrine_ne + 0.35 * rate_up)
        else:
            st.futility_astro = max(0.0, st.futility_astro - rate_dn)
            st.serotonin_5ht = min(0.95, st.serotonin_5ht + 0.15 * rate_dn)
            st.norepinephrine_ne = max(0.15, st.norepinephrine_ne - 0.20 * rate_dn)

        if st.futility_astro >= self.futility_threshold:
            loop_break = True
            self.loop_breaks_total += 1
            st.futility_astro *= 0.25
            st.norepinephrine_ne = min(1.0, st.norepinephrine_ne + 0.20)

        # 8. Overwhelm shield: boost PV/SST divisive damping under high sensory*NE*sigma load
        # Phasic prediction-error surprise boosts NE arousal so overwhelm protection is reachable live
        safe_stim = float(stim_energy) if math.isfinite(float(stim_energy)) else 0.0
        ne_eff = min(1.0, st.norepinephrine_ne + 0.35 * min(1.5, e_norm))
        overwhelm_load = min(1.0, max(0.0, safe_stim) * ne_eff * min(1.0, max(0.0, safe_sig) * 2.0))
        pv_boost = (
            min(2.0, (overwhelm_load - self.overwhelm_threshold) * 4.0)
            if overwhelm_load > self.overwhelm_threshold
            else 0.0
        )

        # 9. Schmitt-trigger sleep hysteresis & metabolic/thermal throttle
        if not st.in_sleep_consolidate:
            opp_quiet = (st.sleep_adenosine >= 0.50 and st.quiet_room_elapsed_s >= 120.0)
            if st.sleep_adenosine >= 0.85 or st.synaptic_thirst >= 0.90 or opp_quiet:
                st.in_sleep_consolidate = True
        else:
            if st.sleep_adenosine <= 0.20 and st.synaptic_thirst <= 0.25 and nrem_epoch_finished:
                st.in_sleep_consolidate = False

        if not st.in_metabolic_throttle:
            if st.energy_hunger >= 0.85 or st.thermal_discomfort() >= 0.75:
                st.in_metabolic_throttle = True
        else:
            if st.energy_hunger <= 0.65 and st.thermal_discomfort() <= 0.45:
                st.in_metabolic_throttle = False

        cur_d = st.allostatic_drive_potential(dt=safe_dt)
        st.last_drive_potential = cur_d
        debt_v = (
            compute_astra_future_obligation_debt(candidate_probs)
            if candidate_probs is not None
            else 0.0
        )
        debt_rpe = 0.0
        if lazy_collapse_skip and debt_v > 0.0:
            # Charge lazy skips/collapses for unresolved compatible futures
            debt_rpe = -self.kappa_debt * debt_v
            st.energy_hunger = min(1.0, st.energy_hunger + 0.02 * debt_v * safe_dt * 40.0)
        elif candidate_probs is not None:
            # Symmetric potential shaping prevents free-energy pumping across alternating states
            debt_rpe = 0.5 * self.kappa_debt * (st.epistemic_debt_v - debt_v)
        st.epistemic_debt_v = debt_v
        rpe = (prev_d - cur_d) + lp_reward + self.alpha_emp * emp_bits + epist_res_rpe + debt_rpe

        da = max(0.0, min(1.0, 0.35 + 0.8 * rpe))
        ach = max(
            0.1,
            min(1.0, 0.25 + 0.45 * st.epistemic_coherence_drive + 0.5 * max(0.0, lp_clean) + 0.25 * social_interaction),
        )
        oxt = max(0.0, min(1.0, 0.6 * social_interaction * (1.0 if entity_verified else 0.5)))
        beta_inv_temp = max(0.4, min(4.0, 2.2 - 1.2 * st.futility_astro + 0.8 * st.serotonin_5ht))

        if st.in_sleep_consolidate:
            mode = "REST_CONSOLIDATE"
            k_budget = 104  # Preserve reserved sensory/vocal floor (32+48+24)
        elif st.in_metabolic_throttle:
            mode = "METABOLIC_THROTTLE"
            k_budget = 128  # Half open-association load while preserving live sensory/vocal floors
        elif loop_break or st.curiosity_appetite >= 0.65 or st.epistemic_coherence_drive >= 0.30:
            mode = "CREATIVE_EXPLORE"
            k_budget = 256
        else:
            mode = "LOGIC"
            k_budget = 256

        return NeuromodulatorOutput(
            dopamine_da=da,
            norepinephrine_ne=st.norepinephrine_ne,
            acetylcholine_ach=ach,
            serotonin_5ht=st.serotonin_5ht,
            oxytocin_oxt=oxt,
            beta_inv_temp=beta_inv_temp,
            homeostatic_rpe=rpe,
            learning_progress=lp_clean,
            empowerment_bits=emp_bits,
            epistemic_resolution_rpe=epist_res_rpe,
            social_plasticity_gate=social_plast_gate,
            habituation_orient_gain=orient_gain,
            overwhelm_pv_boost=pv_boost,
            drive_potential=cur_d,
            loop_break_triggered=loop_break,
            loop_break_area_idx=a if loop_break else -1,
            recommended_mode=mode,
            k_active_budget=k_budget,
            can_solicit_social=can_solicit,
            epistemic_debt=debt_v,
            epistemic_coherence_drive=float(st.epistemic_coherence_drive),
        )
