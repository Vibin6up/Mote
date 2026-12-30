# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Time-domain 16+4-tube Kelly-Lochbaum articulatory vocal waveguide (Sprint B4 / Gate B-04).

Slots directly underneath the invariant 12-DOF `CANONICAL_VOCAL_TRACT_12DOF` bus:
  - 16 oral/pharyngeal cylindrical reflection tubes + 4 nasal side-branch tubes coupled at
    the velum port via an unconditionally passive 3-port Householder scattering junction.
  - 2-port junctions use orthogonal Givens/Kelly-Lochbaum scattering `S = [[t, r], [-r, t]]`
    with wall loss for guaranteed passivity even under rapid articulatory sweeps.
  - Critically damped 2nd-order mass-spring-damper coarticulation filter (`tau_ms` in [18, 35] ms).
  - Four phonetic source mechanisms: LF-like voiced glottal pulse, plosive pressure build/burst,
    Reynolds turbulent fricative jet noise, and open-velum nasal murmur.
  - Zero pre-trained weights: `VocalBabblingCurriculum` provides the online self-supervised
    `22 ms`-sidetone exploration and imitation mechanism for `DIVAVocalController`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mote.column_spec import CANONICAL_VOCAL_TRACT_12DOF, VocalTractPlantSpec


class CoarticulationMassSpringFilter:
    """Critically damped 2nd-order mass-spring-damper smoothing 12-DOF muscle commands."""

    def __init__(self, dof: int = 12, tau_ms: float = 24.0) -> None:
        self.dof = int(dof)
        self.tau_ms = max(18.0, min(35.0, float(tau_ms)))
        self.omega_n = 1000.0 / self.tau_ms  # rad/s
        self.pos = torch.zeros((self.dof,), dtype=torch.float32)
        self.vel = torch.zeros((self.dof,), dtype=torch.float32)

    def reset(self, u_init: Optional[Tensor] = None) -> None:
        if u_init is None:
            self.pos.zero_()
        else:
            self.pos.copy_(torch.clamp(u_init.detach().float().reshape(self.dof), -1.0, 1.0))
        self.vel.zero_()

    def step(self, u_target_12: Tensor, dt: float) -> Tuple[Tensor, Tensor]:
        """Exact closed-form critically damped step over interval `dt` seconds (zero overshoot)."""
        u = torch.clamp(u_target_12.detach().float().reshape(self.dof), -1.0, 1.0)
        h = max(0.0, float(dt))
        if h == 0.0:
            return self.pos.clone(), self.vel.clone()
        w = self.omega_n
        e = self.pos - u
        d = math.exp(-w * h)
        c = self.vel + w * e
        pos_next = torch.clamp(u + d * (e + c * h), -1.0, 1.0)
        vel_next = d * (self.vel - w * c * h)
        self.pos.copy_(pos_next)
        self.vel.copy_(vel_next)
        return self.pos.clone(), self.vel.clone()


# Canonical physiological 12-DOF gestures matching `CANONICAL_VOCAL_TRACT_12DOF`:
# (f0, p_sub, voicing, breath, jaw, tb_fb, tb_hl, tt_c, lip_ap, lip_rnd, velum, pharynx)
CANONICAL_PHONEME_GESTURES_12DOF: Dict[str, Tensor] = {
    "a": torch.tensor([0.0, 0.75, 0.90, -0.75, 0.85, -0.45, -0.75, -0.65, 0.80, -0.55, -0.90, -0.35]),
    "i": torch.tensor([0.1, 0.75, 0.90, -0.75, -0.30, 0.85, 0.72, -0.25, 0.35, -0.70, -0.90, 0.75]),
    "u": torch.tensor([-0.1, 0.75, 0.90, -0.75, -0.35, -0.80, 0.70, -0.55, -0.35, 0.90, -0.90, 0.25]),
    "p": torch.tensor([0.0, 0.85, -0.70, 0.15, -0.65, 0.0, 0.0, -0.50, -0.98, 0.10, -0.95, 0.05]),
    "t": torch.tensor([0.05, 0.85, -0.70, 0.20, -0.25, 0.45, 0.25, 0.98, 0.35, -0.30, -0.95, 0.20]),
    "s": torch.tensor([0.1, 0.85, -0.80, 0.35, -0.25, 0.55, 0.20, 0.70, 0.35, -0.45, -0.95, 0.15]),
    "sh": torch.tensor([0.0, 0.85, -0.80, 0.35, -0.20, 0.20, 0.30, 0.55, 0.25, 0.45, -0.95, 0.05]),
    "m": torch.tensor([-0.05, 0.75, 0.90, -0.70, -0.65, 0.0, -0.10, -0.55, -0.98, 0.05, 0.92, 0.20]),
    "n": torch.tensor([0.0, 0.75, 0.90, -0.70, -0.30, 0.45, 0.20, 0.98, 0.35, -0.25, 0.92, 0.25]),
}


def compute_area_function_16(u_art_12: Tensor) -> Tuple[List[float], float]:
    """Map 12-DOF articulators to 16 oral tube areas (cm^2) and 1 velum coupling area (cm^2).

    Tube layout:
      0..3   pharynx
      4..10  palatovelar / oral body (velum branches at junction 7 -> 8)
      11..13 alveolar / postalveolar blade-tip
      14..15 labial orifice
    """
    if len(CANONICAL_VOCAL_TRACT_12DOF) != 12:
        raise ValueError("Invariant 12-DOF articulatory bus required.")
    u = torch.clamp(u_art_12.detach().float().reshape(12), -1.0, 1.0).tolist()
    jaw = u[4]
    tb_fb = u[5]
    tb_hl = u[6]
    tt_c = u[7]
    lip_ap = u[8]
    lip_rnd = u[9]
    velum = u[10]
    pharynx = u[11]

    # Map normalized tongue front-back (-1 back .. +1 front) to oral constriction center
    tb_center = 6.5 + 3.2 * tb_fb
    # Tongue high-low raises constriction near tb_center
    tb_strength = max(0.0, 0.55 * (tb_hl + 0.55))
    # Pharynx base narrows for /a/ (low-back open oral, narrow pharynx)
    ph_base = 2.8 + 1.8 * pharynx - 0.65 * max(0.0, jaw)
    oral_base = 3.2 + 2.4 * jaw

    areas: List[float] = []
    for k in range(16):
        if k <= 3:
            a = ph_base + 0.15 * k
            # Low-back vowels narrow lower pharynx slightly
            if tb_fb < 0.0 and tb_hl < 0.0:
                a -= 1.3 * (-tb_fb) * (-tb_hl) * math.exp(-((k - 1.5) / 1.8) ** 2)
        elif k <= 10:
            a = oral_base
            if tb_hl > -0.2:
                # Multiplicative vowel shaping floored at 0.45 cm^2 (never self-occludes /i/ or /u/!).
                t_scale = math.exp(-tb_strength * 1.45 * math.exp(-((k - tb_center) / 2.0) ** 2))
                a = max(0.45, a * t_scale)
            else:
                # Open front/low oral cavity widens front tract for /a/
                a += 1.6 * (-tb_hl) * (0.4 + 0.6 * ((k - 4) / 6.0))
        elif k <= 13:
            a = oral_base + 0.4 * max(0.0, jaw)
            # Alveolar / postalveolar constriction driven by tongue tip (/t/ at k=12, /sh/ at k=11)
            if tt_c > 0.15:
                if tt_c >= 0.88:
                    target = 0.02 + 0.015 * (1.0 - tt_c) / 0.12
                    center_k = 12.0
                    blend = 1.0
                else:
                    target = 0.16 + 0.50 * max(0.0, 0.88 - tt_c)
                    center_k = 11.0 if tt_c < 0.63 else 12.0
                    blend = min(1.0, (tt_c - 0.15) / 0.40)
                shape = math.exp(-((k - center_k) / 1.15) ** 2)
                a = a * (1.0 - blend * shape) + target * (blend * shape)
        else:
            # Labial orifice: aperture controls stop vs fricative vs open vowel; rounding shrinks slightly
            if lip_ap <= -0.82:
                target_lip = 0.02 + 0.02 * max(0.0, (lip_ap + 1.0) / 0.18)
                a = target_lip
            elif lip_ap < -0.25:
                frac = (lip_ap + 0.82) / 0.57
                a = 0.08 + 1.45 * frac
            else:
                a = 1.55 + 3.2 * (lip_ap + 0.25) / 1.25
            a *= 1.0 - 0.38 * max(0.0, lip_rnd)
            if k == 14 and lip_ap > -0.82:
                a = max(a, 0.4 * oral_base + 0.6 * a)
        areas.append(max(0.015, min(10.0, float(a))))

    # Velum port opens smoothly for nasals when velum > 0
    if velum <= -0.2:
        a_velum = 0.0
    elif velum >= 0.35:
        a_velum = min(2.5, 0.9 + 1.55 * (velum - 0.35) / 0.65)
    else:
        a_velum = 0.9 * (velum + 0.2) / 0.55
    return areas, max(0.0, float(a_velum))


class KellyLochbaumVocalWaveguide12DOF:
    """16-oral + 4-nasal tube unconditionally passive scattering waveguide at 24 kHz."""

    N_ORAL: int = 16
    N_NASAL: int = 4
    VELUM_ORAL_IDX: int = 7  # 3-port junction between oral[7], oral[8], nasal[0]
    WALL_LOSS: float = 0.994

    def __init__(
        self,
        *,
        sample_rate_hz: int = 24_000,
        tick_dt: float = 0.025,
        tau_ms: float = 24.0,
        n_subblocks: int = 12,
        seed: int = 2026,
    ) -> None:
        self.sample_rate_hz = int(sample_rate_hz)
        self.tick_dt = float(tick_dt)
        self.frame_samples = int(round(self.sample_rate_hz * self.tick_dt))
        self.n_subblocks = max(1, int(n_subblocks))
        self.coart = CoarticulationMassSpringFilter(dof=12, tau_ms=tau_ms)
        self._noise_gen = torch.Generator(device="cpu").manual_seed(seed)

        # Delay-line states (forward f and backward b waves)
        self._f_oral: List[float] = [0.0] * self.N_ORAL
        self._b_oral: List[float] = [0.0] * self.N_ORAL
        self._f_nasal: List[float] = [0.0] * self.N_NASAL
        self._b_nasal: List[float] = [0.0] * self.N_NASAL
        self._nasal_areas: List[float] = [1.8, 1.6, 1.3, 0.9]

        self._glottal_phase: float = 0.0
        self._p_oral: float = 0.0
        self._prev_min_area: float = 1.5
        self._burst_amp: float = 0.0
        self._burst_pos: int = 14
        self._prev_rad: float = 0.0
        self._prev_noise_s: float = 0.0
        self._prev_fric_lp: float = 0.0
        self._initialized: bool = False

    def reset_state(self, u_init: Optional[Tensor] = None) -> None:
        self._f_oral = [0.0] * self.N_ORAL
        self._b_oral = [0.0] * self.N_ORAL
        self._f_nasal = [0.0] * self.N_NASAL
        self._b_nasal = [0.0] * self.N_NASAL
        self._glottal_phase = 0.0
        self._p_oral = 0.0
        self._prev_min_area = 1.5
        self._burst_amp = 0.0
        self._prev_rad = 0.0
        self._prev_noise_s = 0.0
        self._prev_fric_lp = 0.0
        self.coart.reset(u_init)
        self._initialized = u_init is not None

    @property
    def intraoral_pressure(self) -> float:
        return float(self._p_oral)

    @property
    def current_articulator_pos(self) -> Tensor:
        return self.coart.pos.clone()

    @staticmethod
    def _glottal_lf_sample(phase: float) -> float:
        """Zero-DC asymmetric Rosenberg/LF-like glottal flow derivative pulse over [0, 1)."""
        oq = 0.62
        tp = 0.42
        if phase < tp:
            return math.sin(math.pi * phase / (2.0 * tp)) * 0.65
        if phase < oq:
            # Exact area balance: int_0^tp 0.65*sin(pi*t/(2*tp)) dt == int_tp^oq 1.365*sin(...) dt
            frac = (phase - tp) / (oq - tp)
            return -1.365 * math.sin(math.pi * frac)
        return 0.0

    def synthesize_frame(
        self,
        u_art: Tensor,
        *,
        g_spk: bool = True,
        lombard_boost: float = 0.0,
    ) -> Tensor:
        """Render a continuous-phase 24 kHz causal 1-delay Householder Kelly-Lochbaum frame."""
        u_tgt = torch.clamp(u_art.detach().float().reshape(12), -1.0, 1.0)
        if not g_spk:
            # Passive coarticulation relaxation & pressure decay while silent (no snap clicks!)
            if self._initialized:
                self.coart.step(u_tgt, self.tick_dt)
            self._p_oral *= 0.25
            self._burst_amp *= 0.2
            self._b_oral = [x * 0.2 for x in self._b_oral]
            self._b_nasal = [x * 0.2 for x in self._b_nasal]
            return torch.zeros((self.frame_samples,), dtype=torch.float32)

        if not self._initialized:
            self.coart.reset(u_tgt)
            self._initialized = True

        n_samp = self.frame_samples
        sr = float(self.sample_rate_hz)
        sub_len = n_samp // self.n_subblocks
        rem = n_samp - sub_len * self.n_subblocks
        noise_vec = torch.randn((n_samp,), generator=self._noise_gen, dtype=torch.float32).tolist()
        out = [0.0] * n_samp

        b_o = self._b_oral
        b_n = self._b_nasal
        nasal_a = self._nasal_areas
        wall = self.WALL_LOSS
        r_g = 0.85
        r_n = -0.80
        t_n = math.sqrt(max(0.0, 1.0 - r_n * r_n))

        phase = self._glottal_phase
        p_oral = self._p_oral
        prev_min_a = self._prev_min_area
        burst_amp = self._burst_amp
        burst_pos = self._burst_pos
        prev_rad = self._prev_rad
        prev_ns = self._prev_noise_s
        prev_flp = self._prev_fric_lp

        s_idx = 0
        for sb in range(self.n_subblocks):
            block_n = sub_len + (1 if sb < rem else 0)
            dt_sb = float(block_n) / sr
            u_cur, _ = self.coart.step(u_tgt, dt_sb)
            uc = u_cur.tolist()

            f0 = max(85.0, min(340.0, 170.0 * (2.0 ** uc[0])))
            dphase = f0 / sr
            p_sub = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 2.5 * uc[1] + float(lombard_boost)))))
            voicing = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, 3.0 * uc[2]))))
            breath = 0.30 / (1.0 + math.exp(-max(-20.0, min(20.0, 2.5 * uc[3]))))

            areas, a_velum = compute_area_function_16(u_cur)
            min_a = min(areas)
            k_min = areas.index(min_a)

            # Symmetric Householder 2-port coefficients (matches 3-port velum limit at w2 -> 0!)
            rk = [0.0] * (self.N_ORAL - 1)
            tk = [0.0] * (self.N_ORAL - 1)
            for k in range(self.N_ORAL - 1):
                a0, a1 = areas[k], areas[k + 1]
                r = (a0 - a1) / (a0 + a1)
                rk[k] = r
                tk[k] = math.sqrt(max(0.0, 1.0 - r * r))

            nrk = [0.0] * (self.N_NASAL - 1)
            ntk = [0.0] * (self.N_NASAL - 1)
            na0_eff = max(0.0, a_velum)
            for k in range(self.N_NASAL - 1):
                a0 = max(0.015, na0_eff) if k == 0 else nasal_a[k]
                a1 = nasal_a[k + 1]
                r = (a0 - a1) / (a0 + a1)
                nrk[k] = r
                ntk[k] = math.sqrt(max(0.0, 1.0 - r * r))

            # Continuous 3-port Householder velum junction S = 2 w w^T - I (exact 2-port limit when vc==0)
            va = areas[self.VELUM_ORAL_IDX]
            vb = areas[self.VELUM_ORAL_IDX + 1]
            vc = na0_eff
            inv_s = 1.0 / max(1e-8, va + vb + vc)
            w0 = math.sqrt(va * inv_s)
            w1 = math.sqrt(vb * inv_s)
            w2 = math.sqrt(vc * inv_s)

            # Closed lips (+0.995 rigid reflection, muted transmission) -> open lips (-0.85 acoustic rad)
            frac_open = max(0.0, (areas[15] - 0.045) / (areas[15] + 0.12))
            r_l = max(-0.85, min(0.995, 0.995 - 1.845 * frac_open))
            t_l = math.sqrt(max(0.0, 1.0 - r_l * r_l))

            # Plosive occlusion vs velum venting (nasals NEVER charge plosive pressure!)
            is_occluded = (min_a < 0.065) and (a_velum < 0.12)
            if is_occluded:
                alpha_p = 1.0 - math.exp(-dt_sb / 0.012)
                p_oral = p_oral + alpha_p * (p_sub - p_oral)
            else:
                if prev_min_a < 0.095 and min_a >= 0.095 and p_oral > 0.12:
                    burst_amp = max(burst_amp, min(1.2, 1.35 * p_oral))
                    burst_pos = max(1, min(self.N_ORAL - 2, k_min))
                    p_oral *= 0.25
                else:
                    p_oral *= math.exp(-dt_sb / 0.015)
            prev_min_a = min_a

            # Reynolds fricative jet intensity, shunted cleanly when velum opens (zero /n/ hiss!)
            fric_gain = 0.0
            velum_shunt = (min_a * min_a + 1e-4) / (min_a * min_a + na0_eff * na0_eff + 1e-4)
            if 0.05 <= min_a <= 0.40 and p_sub > 0.12 and velum_shunt > 0.25:
                fric_gain = p_sub * 0.45 * velum_shunt * math.exp(-((min_a - 0.18) / 0.14) ** 2)
                fric_pos = max(1, min(self.N_ORAL - 1, k_min + 1))
                fric_hp = 0.90 if k_min >= 12 else 0.45
            else:
                fric_pos = 13
                fric_hp = 0.6

            transglottal = max(0.0, p_sub - 0.85 * p_oral)

            for _ in range(block_n):
                ns = noise_vec[s_idx]
                gl = self._glottal_lf_sample(phase)
                phase += dphase
                if phase >= 1.0:
                    phase -= 1.0

                # Causal 1-delay-per-section staggered Householder sweep (zero checkerboard decoupling!)
                src = transglottal * (voicing * gl + breath * ns * 0.22)
                f_cur = (src + r_g * b_o[0]) * wall
                nb_o = [0.0] * self.N_ORAL
                nb_n = [0.0] * self.N_NASAL
                f_nas_in = 0.0

                for k in range(self.N_ORAL - 1):
                    bk1 = b_o[k + 1]
                    if k == self.VELUM_ORAL_IDX:
                        bn0 = b_n[0]
                        p_dot = 2.0 * (w0 * f_cur + w1 * bk1 + w2 * bn0)
                        nb_o[k] = (p_dot * w0 - f_cur) * wall
                        f_cur = (p_dot * w1 - bk1) * wall
                        f_nas_in = (p_dot * w2 - bn0) * wall
                    else:
                        r = rk[k]
                        t = tk[k]
                        nb_o[k] = (r * f_cur + t * bk1) * wall
                        f_cur = (t * f_cur - r * bk1) * wall

                    if fric_gain > 0.0 and (k + 1) == fric_pos:
                        hp_ns = ns - fric_hp * prev_ns
                        prev_ns = ns
                        if fric_hp < 0.6:
                            prev_flp = 0.55 * prev_flp + 0.45 * hp_ns
                            f_cur += fric_gain * prev_flp
                        else:
                            f_cur += fric_gain * hp_ns
                    if burst_amp > 1e-4 and (k + 1) == burst_pos:
                        f_cur += burst_amp * (0.65 * (ns - 0.5 * prev_ns) + 0.35)
                        burst_amp *= 0.965

                nb_o[self.N_ORAL - 1] = (r_l * f_cur) * wall
                y_lip = t_l * f_cur

                # 4-tube nasal branch (continuous coupling via w2; silent when velum closed)
                if na0_eff > 1e-6:
                    fn_cur = f_nas_in
                    for k in range(self.N_NASAL - 1):
                        r = nrk[k]
                        t = ntk[k]
                        bn1 = b_n[k + 1]
                        nb_n[k] = (r * fn_cur + t * bn1) * wall
                        fn_cur = (t * fn_cur - r * bn1) * wall
                    nb_n[self.N_NASAL - 1] = (r_n * fn_cur) * wall
                    y_nos = t_n * fn_cur
                else:
                    y_nos = 0.0

                b_o = nb_o
                b_n = nb_n

                # Radiated pressure sum from lips + nostrils + mild radiation high-pass
                y = y_lip + 1.35 * y_nos
                y_rad = y - 0.72 * prev_rad
                prev_rad = y
                out[s_idx] = 0.68 * math.tanh(y_rad * 1.15)
                s_idx += 1

        self._b_oral = b_o
        self._b_nasal = b_n
        self._glottal_phase = phase
        self._p_oral = p_oral
        self._prev_min_area = prev_min_a
        self._burst_amp = burst_amp
        self._burst_pos = burst_pos
        self._prev_rad = prev_rad
        self._prev_noise_s = prev_ns
        self._prev_fric_lp = prev_flp
        return torch.tensor(out, dtype=torch.float32)


@dataclass
class BabbleStepResult:
    forward_error: float
    lp_curiosity: float
    cochlear_env_24: Tensor
    source_tag: str


class VocalBabblingCurriculum:
    """Self-supervised 22 ms-sidetone babbling & imitation mechanism (zero pre-baked weights)."""

    def __init__(
        self,
        *,
        sample_rate_hz: int = 24_000,
        tick_dt: float = 0.025,
        seed: int = 2026,
    ) -> None:
        from mote.io_cradle import (
            DIVAVocalController,
            DifferentiableVocalTract12DOF,
            VirtualSidetoneAndCochlearEars,
        )

        spec = VocalTractPlantSpec(active_backend="kelly_lochbaum_1d_v2")
        self.vocal_tract = DifferentiableVocalTract12DOF(
            spec=spec, sample_rate_hz=sample_rate_hz, tick_dt=tick_dt, seed=seed
        )
        self.ears = VirtualSidetoneAndCochlearEars(
            spec=spec, sample_rate_hz=sample_rate_hz, tick_dt=tick_dt, seed=seed
        )
        self.diva = DIVAVocalController(n_bands=24, dof=12, seed=seed)
        self._prev_u_cmd = torch.zeros((12,), dtype=torch.float32)
        self._prev_g_spk: bool = False
        self.err_ema_slow: float = 0.0
        self.err_ema_fast: float = 0.0
        self.tick: int = 0
        self._gen = torch.Generator(device="cpu").manual_seed(seed + 17)

    def run_babble_step(
        self,
        u_cmd_12: Tensor,
        *,
        g_spk: bool = True,
        inject_white_noise: bool = False,
        lr_fwd: float = 0.16,
    ) -> BabbleStepResult:
        """Execute one 25 ms tick pairing articulatory command with its 22 ms delayed sidetone."""
        self.tick += 1
        u = torch.clamp(u_cmd_12.detach().float().reshape(12), -1.0, 1.0)
        pcm = self.vocal_tract.synthesize_frame(u, g_spk=g_spk)
        mic_noise = (
            torch.randn((pcm.numel(),), generator=self._gen, dtype=torch.float32) * 0.25
            if inject_white_noise
            else None
        )
        aud = self.ears.process_tick(
            speaker_pcm=pcm,
            g_spk=g_spk,
            aec_mic_pcm=mic_noise,
            tick=self.tick,
        )

        # Match the 22 ms delayed sidetone against the command issued on the previous tick
        if self._prev_g_spk:
            fwd_err = self.diva.adapt_from_sidetone(
                self._prev_u_cmd, aud.cochlear_env_24, lr_fwd=lr_fwd
            )
            self.err_ema_slow = 0.85 * self.err_ema_slow + 0.15 * fwd_err
            self.err_ema_fast = 0.55 * self.err_ema_fast + 0.45 * fwd_err
            lp = max(0.0, self.err_ema_slow - self.err_ema_fast)
        else:
            fwd_err = 0.0
            lp = 0.0

        self._prev_u_cmd = u.clone()
        self._prev_g_spk = bool(g_spk)
        return BabbleStepResult(
            forward_error=float(fwd_err),
            lp_curiosity=float(lp),
            cochlear_env_24=aud.cochlear_env_24,
            source_tag=aud.source_tag.value,
        )

    def imitate_target(
        self,
        target_cochlear_24: Tensor,
        *,
        steps: int = 24,
        lr_fwd: float = 0.14,
        lr_inv: float = 0.18,
    ) -> Tuple[float, float]:
        """Adapt DIVA forward + inverse maps online to reduce distance to `target_cochlear_24`."""
        tgt = target_cochlear_24.detach().float().reshape(24)
        errs: List[float] = []
        for s in range(max(2, int(steps))):
            u_plan = self.diva.plan_articulators(tgt)
            # Mild exploration early during babble-to-imitation ramp
            if s < steps // 3:
                u_plan = torch.clamp(
                    u_plan + 0.08 * torch.randn((12,), generator=self._gen), -1.0, 1.0
                )
            pcm = self.vocal_tract.synthesize_frame(u_plan, g_spk=True)
            aud = self.ears.process_tick(speaker_pcm=pcm, g_spk=True, tick=self.tick + s + 1)
            obs = aud.cochlear_env_24
            if s >= 1:
                self.diva.adapt_from_sidetone(
                    self._prev_u_cmd,
                    obs,
                    target_cochlear_24=tgt,
                    lr_fwd=lr_fwd,
                    lr_inv=lr_inv,
                )
                errs.append(float((tgt - obs).norm().item()))
            self._prev_u_cmd = u_plan.clone()
            self._prev_g_spk = True
        self.tick += max(2, int(steps))
        return (errs[0], errs[-1]) if errs else (0.0, 0.0)
