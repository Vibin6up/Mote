# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Live Phase-1 sensory-vocal cradle for Tori (12-DOF vocal tract, 22 ms sidetone, SC camera)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

import torch
from torch import Tensor

from mote.callosum import EpistemicQuestion
from mote.column_spec import CANONICAL_VOCAL_TRACT_12DOF, VocalTractPlantSpec


class SourceTag(str, Enum):
    """Provenance and sensory-agency tags separating internal thought, self-speech & external input."""

    VERIFIED = "VERIFIED"
    HYPOTHESIS = "HYPOTHESIS"
    SELF_INNER = "SELF_INNER"
    SELF_VOCAL = "SELF_VOCAL"
    OTHER_AGENT = "OTHER_AGENT"
    VOCAL_ACTUATOR_FAULT = "VOCAL_ACTUATOR_FAULT"
    QUIET_ROOM = "QUIET_ROOM"


def _project_to_subunit_spinors(
    vec: Tensor,
    proj_mat: Tensor,
    phi_min: float = 0.04,
    phi_max: float = 0.96,
) -> Tensor:
    """Map a feature vector linearly to Stage-II sub-unit SU(2) spinors in [phi_min, phi_max]."""
    raw = (proj_mat @ vec.float()).view(-1, 4)
    n2 = (raw * raw).sum(dim=-1, keepdim=True)
    # Smooth radial compression into [phi_min, phi_max] (zero LayerNorm/BatchNorm)
    target_phi = phi_min + (phi_max - phi_min) * (n2 / (1.0 + n2))
    scale = torch.sqrt(target_phi / n2.clamp_min(1e-8))
    out = raw * scale
    zero_mask = (n2.squeeze(-1) < 1e-8)
    if bool(zero_mask.any().item()):
        out[zero_mask, 0] = math.sqrt(phi_min)
        out[zero_mask, 1:] = 0.0
    return out


class DifferentiableVocalTract12DOF:
    """Upgradeable 12-DOF physiological virtual vocal tract synthesizing 24 kHz speech fluidly.

    Driven exclusively by `CANONICAL_VOCAL_TRACT_12DOF` normalized in `[-1, 1]`. Zero external
    hardcoded TTS engines. Supports live backend upgrades across:
      - `waveguide_1d_v1`
      - `kelly_lochbaum_1d_v2`
      - `aero_acoustic_2d_v2`
      - `human_fidelity_3d_v3`
    """

    def __init__(
        self,
        spec: Optional[VocalTractPlantSpec] = None,
        *,
        sample_rate_hz: int = 24_000,
        tick_dt: float = 0.025,
        n_harmonics: int = 28,
        seed: int = 2026,
    ) -> None:
        self.spec = spec or VocalTractPlantSpec()
        self.sample_rate_hz = int(sample_rate_hz)
        self.tick_dt = float(tick_dt)
        self.frame_samples = int(round(self.sample_rate_hz * self.tick_dt))
        self.n_harmonics = int(n_harmonics)
        self.active_backend: str = self.spec.active_backend
        self._phase: float = 0.0
        self._t_grid = torch.arange(self.frame_samples, dtype=torch.float32) / float(self.sample_rate_hz)
        self._k_harm = torch.arange(1, self.n_harmonics + 1, dtype=torch.float32).unsqueeze(1)
        self._noise_gen = torch.Generator(device="cpu").manual_seed(seed)
        from mote.vocal_waveguide import KellyLochbaumVocalWaveguide12DOF

        self._kelly_lochbaum = KellyLochbaumVocalWaveguide12DOF(
            sample_rate_hz=self.sample_rate_hz,
            tick_dt=self.tick_dt,
            seed=seed,
        )

    def upgrade_backend(self, new_backend: str) -> str:
        """Hot-swap acoustic renderer underneath the invariant 12-DOF articulatory bus."""
        if new_backend not in self.spec.supported_backends:
            raise ValueError(
                f"Unsupported vocal tract backend {new_backend!r}; expected one of {self.spec.supported_backends}."
            )
        prev = self.active_backend
        self.active_backend = new_backend
        return prev

    def _decode_physiology(
        self,
        u_art: Tensor,
        lombard_boost: float = 0.0,
    ) -> Tuple[float, float, float, float, float, float, float, float, float, float]:
        u = torch.clamp(u_art.detach().float().reshape(12), -1.0, 1.0)
        f0 = float(170.0 * (2.0 ** float(u[0].item())))
        f0 = max(85.0, min(340.0, f0))
        p_sub = float(torch.sigmoid(2.5 * u[1] + float(lombard_boost)).item())
        voicing = float(torch.sigmoid(3.0 * u[2]).item())
        breath = float((0.30 * torch.sigmoid(2.5 * u[3])).item())

        jaw = float(u[4].item())
        tb_fb = float(u[5].item())
        tb_hl = float(u[6].item())
        tt_c = float(u[7].item())
        lip_ap = float(u[8].item())
        lip_rnd = float(u[9].item())
        velum = float(u[10].item())
        pharynx = float(u[11].item())

        f1 = max(240.0, min(880.0, 520.0 + 180.0 * jaw - 160.0 * tb_hl + 55.0 * lip_ap - 45.0 * pharynx))
        f2 = max(720.0, min(2600.0, 1550.0 + 620.0 * tb_fb - 220.0 * lip_rnd + 95.0 * tt_c + 60.0 * tb_hl))
        f3 = max(2000.0, min(3500.0, 2650.0 - 260.0 * tt_c + 180.0 * pharynx - 140.0 * lip_rnd + 90.0 * lip_ap))
        g_nasal = float((0.45 * torch.sigmoid(2.5 * torch.tensor(velum))).item())

        if self.active_backend in ("aero_acoustic_2d_v2", "human_fidelity_3d_v3"):
            # 2D lip-radiation impedance coupling shifts formants slightly upward
            f1 *= 1.045
            f2 *= 1.045
            f3 *= 1.045
        return f0, p_sub, voicing, breath, f1, f2, f3, g_nasal, tt_c, lip_ap

    def synthesize_frame(
        self,
        u_art: Tensor,
        *,
        g_spk: bool = True,
        lombard_boost: float = 0.0,
    ) -> Tensor:
        """Render a continuous-phase 24 kHz frame (`frame_samples`, float32). Silent if `not g_spk`."""
        if not g_spk:
            if self.active_backend == "kelly_lochbaum_1d_v2":
                return self._kelly_lochbaum.synthesize_frame(u_art, g_spk=False, lombard_boost=lombard_boost)
            return torch.zeros((self.frame_samples,), dtype=torch.float32)

        if self.active_backend == "kelly_lochbaum_1d_v2":
            return self._kelly_lochbaum.synthesize_frame(u_art, g_spk=True, lombard_boost=lombard_boost)

        f0, p_sub, voicing, breath, f1, f2, f3, g_nasal, tt_c, _ = self._decode_physiology(
            u_art, lombard_boost=lombard_boost
        )
        phase_t = self._phase + (2.0 * math.pi * f0) * self._t_grid
        self._phase = float((self._phase + 2.0 * math.pi * f0 * self.tick_dt) % (2.0 * math.pi))

        freqs = self._k_harm.squeeze(1) * f0
        nyq_mask = (freqs < (0.45 * self.sample_rate_hz)).float()
        gains = (
            0.85 / (1.0 + ((freqs - f1) / 85.0) ** 2)
            + 0.65 / (1.0 + ((freqs - f2) / 130.0) ** 2)
            + 0.40 / (1.0 + ((freqs - f3) / 190.0) ** 2)
            + g_nasal / (1.0 + ((freqs - 280.0) / 70.0) ** 2)
        )
        if self.active_backend in ("aero_acoustic_2d_v2", "human_fidelity_3d_v3"):
            # Lip radiation +6 dB/oct boost (sqrt-scaled for energy stability)
            gains = gains * torch.sqrt(torch.clamp(freqs / 1000.0, min=0.25))
        if self.active_backend == "human_fidelity_3d_v3":
            # Piriform-sinus speaker resonance near 4.2 kHz
            gains = gains + 0.22 / (1.0 + ((freqs - 4200.0) / 300.0) ** 2)

        harm_rolloff = 1.0 / (self._k_harm.squeeze(1) ** 1.1)
        amp = (gains * harm_rolloff * nyq_mask).unsqueeze(1)
        voiced = (amp * torch.sin(self._k_harm * phase_t.unsqueeze(0))).sum(dim=0)

        # Glottal aspiration & alveolar fricative turbulence
        noise = torch.randn((self.frame_samples,), generator=self._noise_gen, dtype=torch.float32)
        asp = breath * noise * 0.25
        fric = 0.0
        if self.active_backend in ("aero_acoustic_2d_v2", "human_fidelity_3d_v3") and tt_c > 0.35:
            # High-frequency carrier modulation around 5.2 kHz for alveolar constriction
            fric_env = min(1.0, (tt_c - 0.35) / 0.65)
            fric = 0.22 * fric_env * noise * torch.sin(2.0 * math.pi * 5200.0 * self._t_grid)

        pcm = p_sub * (voicing * voiced + asp + fric)
        return 0.60 * torch.tanh(pcm * 0.85)


class DIVAVocalController:
    """Biophysical linear forward/inverse articulatory-auditory controller (zero LayerNorm/MLPs)."""

    def __init__(self, n_bands: int = 24, dof: int = 12, seed: int = 77) -> None:
        self.n_bands = int(n_bands)
        self.dof = int(dof)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        self.w_fwd = torch.randn((self.n_bands, self.dof), generator=gen, dtype=torch.float32) * 0.15
        # Zero-bias Softplus (beta=4) keeps all 24 cochlear bands smoothly differentiable!
        self.b_fwd = torch.full((self.n_bands,), -0.25, dtype=torch.float32)
        self.w_inv = torch.randn((self.dof, self.n_bands), generator=gen, dtype=torch.float32) * 0.12
        self.b_inv = torch.zeros((self.dof,), dtype=torch.float32)
        self._softplus_beta: float = 4.0

    def plan_articulators(self, target_cochlear_24: Tensor) -> Tensor:
        t = target_cochlear_24.detach().float().reshape(self.n_bands)
        return torch.tanh(self.w_inv @ t + self.b_inv)

    def predict_cochlear(self, u_art: Tensor, g_spk: bool = True) -> Tensor:
        if not g_spk:
            return torch.zeros((self.n_bands,), dtype=torch.float32)
        u = torch.clamp(u_art.detach().float().reshape(self.dof), -1.0, 1.0)
        return torch.nn.functional.softplus(self.w_fwd @ u + self.b_fwd, beta=self._softplus_beta)

    def adapt_from_sidetone(
        self,
        u_art_delayed: Tensor,
        observed_cochlear_24: Tensor,
        target_cochlear_24: Optional[Tensor] = None,
        *,
        lr_fwd: float = 0.12,
        lr_inv: float = 0.08,
    ) -> float:
        """Adapt smooth Softplus forward efference model & Jacobian-transpose inverse map."""
        u = torch.clamp(u_art_delayed.detach().float().reshape(self.dof), -1.0, 1.0)
        obs = observed_cochlear_24.detach().float().reshape(self.n_bands)
        z = self.w_fwd @ u + self.b_fwd
        pred = torch.nn.functional.softplus(z, beta=self._softplus_beta)
        sig_z = torch.sigmoid(self._softplus_beta * z)
        err_fwd = obs - pred
        # Damped Gauss-Newton scaling on Softplus slope eliminates slow tail convergence
        gn_scale = sig_z / (sig_z * sig_z + 0.04)
        grad_in = err_fwd * gn_scale
        denom = 1.0 + float((u * u).sum().item())
        self.w_fwd += (lr_fwd / denom) * torch.outer(grad_in, u)
        self.b_fwd += (lr_fwd / denom) * grad_in

        if target_cochlear_24 is not None:
            tgt = target_cochlear_24.detach().float().reshape(self.n_bands)
            aud_err = tgt - obs
            jac = (sig_z.unsqueeze(1) * self.w_fwd) * (1.0 - u * u).unsqueeze(0)
            u_err = jac.T @ aud_err
            # Normalize by signal energy + small floor so quiet ERB targets still adapt smoothly
            t_denom = 0.05 + float((tgt * tgt).sum().item())
            self.w_inv += (lr_inv / t_denom) * torch.outer(u_err, tgt)
            self.b_inv += (lr_inv / t_denom) * u_err
            # Direct motor-babbling inverse consistency strictly during self-babbling (tgt ~= obs)
            # so imitation gradient descent (tgt != obs) is never pulled back to the wrong gesture!
            if float(aud_err.norm().item()) <= 1e-4 and float(obs.norm().item()) > 1e-4:
                u_hat = torch.tanh(self.w_inv @ obs + self.b_inv)
                babble_err = (u - u_hat) * (1.0 - u_hat * u_hat)
                obs_den = 0.05 + float((obs * obs).sum().item())
                self.w_inv += (0.5 * lr_inv / obs_den) * torch.outer(babble_err, obs)
                self.b_inv += (0.5 * lr_inv / obs_den) * babble_err

        return float(err_fwd.norm().item())

    def acoustic_jacobian(
        self,
        u_art: Tensor,
        *,
        g_spk: bool = True,
        speaker_operational: bool = True,
    ) -> Tensor:
        """Return exact (n_bands, dof) Softplus*tanh sensorimotor Jacobian."""
        if not g_spk or not speaker_operational:
            return torch.zeros((self.n_bands, self.dof), dtype=torch.float32)
        u = torch.clamp(u_art.detach().float().reshape(self.dof), -1.0, 1.0)
        z = self.w_fwd @ u + self.b_fwd
        sig_z = torch.sigmoid(self._softplus_beta * z)
        return (sig_z.unsqueeze(1) * self.w_fwd) * (1.0 - u * u).unsqueeze(0)


class Crus12AdaptiveDelayFilter:
    """12-tap (300 ms @ 40 Hz) cerebellar adaptive delay-line filter for virtual sidetone."""

    def __init__(self, n_taps: int = 12, n_bands: int = 24, nlms_lr: float = 0.05) -> None:
        self.n_taps = int(n_taps)
        self.n_bands = int(n_bands)
        self.nlms_lr = float(nlms_lr)
        self.cd_ring = torch.zeros((self.n_taps, self.n_bands), dtype=torch.float32)
        # Initialized for 22 ms human mouth-to-ear micro-delay on a 25 ms tick (0.12 tap-0, 0.88 tap-1)
        w = torch.zeros((self.n_taps,), dtype=torch.float32)
        w[0] = 0.12
        if self.n_taps > 1:
            w[1] = 0.88
        self.tap_weights = w

    def step_predict(self, current_cd_24: Tensor) -> Tensor:
        """Shift corollary-discharge envelope into ring and emit predicted delayed sidetone."""
        cd = current_cd_24.detach().float().reshape(self.n_bands)
        self.cd_ring = torch.roll(self.cd_ring, shifts=1, dims=0)
        self.cd_ring[0] = cd
        return (self.tap_weights.unsqueeze(-1) * self.cd_ring).sum(dim=0)

    def adapt_nlms(self, observed_24: Tensor) -> None:
        """Normalized LMS update strictly during clean SELF_VOCAL frames (never rings)."""
        obs = observed_24.detach().float().reshape(self.n_bands)
        pred = (self.tap_weights.unsqueeze(-1) * self.cd_ring).sum(dim=0)
        err = obs - pred
        # Per-tap energy projection
        num = (self.cd_ring * err.unsqueeze(0)).sum(dim=-1)
        den = 0.05 + float((self.cd_ring * self.cd_ring).sum().item())
        self.tap_weights = torch.clamp(self.tap_weights + self.nlms_lr * (num / den), min=0.0, max=1.5)
        wsum = float(self.tap_weights.sum().item())
        if wsum > 1.05:
            # Passive unity-gain cap (never amplifies sidetone by 1.5x!).
            self.tap_weights = self.tap_weights * (1.0 / wsum)


@dataclass(frozen=True)
class AuditoryTickOutput:
    ear_pcm: Tensor
    delayed_sidetone_pcm: Tensor
    cochlear_env_24: Tensor
    attenuated_cochlear_24: Tensor
    predicted_self_24: Tensor
    spinors_hl_32x4: Tensor
    spinors_hr_32x4: Tensor
    voice_cue_128: Tensor
    source_tag: SourceTag
    barge_in_stn_brake: bool
    theta_syllable_reset: bool
    lombard_boost: float
    spectral_flatness: float
    question: Optional[EpistemicQuestion]


class VirtualSidetoneAndCochlearEars:
    """22 ms feedback-free virtual sidetone tee + 24-band cochlear bank + 5-state agency detector."""

    def __init__(
        self,
        spec: Optional[VocalTractPlantSpec] = None,
        *,
        sample_rate_hz: int = 24_000,
        tick_dt: float = 0.025,
        n_bands: int = 24,
        embed_dim: int = 128,
        seed: int = 314,
    ) -> None:
        self.spec = spec or VocalTractPlantSpec()
        self.sample_rate_hz = int(sample_rate_hz)
        self.tick_dt = float(tick_dt)
        self.frame_samples = int(round(self.sample_rate_hz * self.tick_dt))
        self.n_bands = int(n_bands)
        self.embed_dim = int(embed_dim)

        self.delay_samples = int(round(self.spec.virtual_sidetone_delay_ms * 1e-3 * self.sample_rate_hz))
        self._sidetone_fifo = torch.zeros((self.delay_samples,), dtype=torch.float32)

        # Precomputed overlapping ERB / constant-Q mel-cochlear power filterbank over rfft bins
        # (80 Hz .. 7,600 Hz, ZERO spectral blind spots between 600-sample FFT bins!).
        self._hann = torch.hann_window(self.frame_samples, dtype=torch.float32)
        self._fft_norm = 2.0 / float(self._hann.sum().item())
        n_bins = self.frame_samples // 2 + 1
        bin_hz = torch.linspace(0.0, 0.5 * float(self.sample_rate_hz), n_bins, dtype=torch.float32)

        def _hz_to_erb(f_hz: float) -> float:
            return 21.4 * math.log10(4.37e-3 * f_hz + 1.0)

        def _erb_to_hz(e_val: float) -> float:
            return (10.0 ** (e_val / 21.4) - 1.0) / 4.37e-3

        e_edges = torch.linspace(_hz_to_erb(80.0), _hz_to_erb(7600.0), self.n_bands + 2, dtype=torch.float64)
        hz_edges = torch.tensor([_erb_to_hz(float(ev)) for ev in e_edges.tolist()], dtype=torch.float32)
        erb_fb = torch.zeros((self.n_bands, n_bins), dtype=torch.float32)
        for m in range(self.n_bands):
            f_lo, f_c, f_hi = float(hz_edges[m]), float(hz_edges[m + 1]), float(hz_edges[m + 2])
            up = ((bin_hz - f_lo) / max(1e-3, f_c - f_lo)).clamp(0.0, 1.0)
            dn = ((f_hi - bin_hz) / max(1e-3, f_hi - f_c)).clamp(0.0, 1.0)
            tri = torch.minimum(up, dn)
            # Ensure every band always captures its nearest FFT bin even in tight low-frequency spacing
            if float(tri.sum().item()) < 1e-6:
                nearest = int((bin_hz - f_c).abs().argmin().item())
                tri[nearest] = 1.0
            else:
                # Peak-normalized ERB Parseval energy (zero inter-bin blind spots, strong vowel SNR)
                tri = tri / tri.amax().clamp_min(1e-6)
            erb_fb[m] = tri
        self._erb_fb = erb_fb

        self.crus_filter = Crus12AdaptiveDelayFilter(n_taps=self.spec.crus1_2_delay_taps, n_bands=self.n_bands)
        self._prev_env = torch.zeros((self.n_bands,), dtype=torch.float32)
        self._theta_ring = torch.zeros((8, self.n_bands), dtype=torch.float32)
        self._tx_hist_pcm = torch.zeros((12 * self.frame_samples,), dtype=torch.float32)
        self.ambient_noise_24 = torch.zeros((self.n_bands,), dtype=torch.float32)
        self._ticks_since_reset: int = 8
        self._prev_norm: float = 0.0

        gen = torch.Generator(device="cpu").manual_seed(seed)
        self._proj_hl = torch.randn((32 * 4, self.n_bands * 2), generator=gen, dtype=torch.float32) * 0.25
        self._proj_hr = torch.randn((32 * 4, self.n_bands * 2), generator=gen, dtype=torch.float32) * 0.25
        self._proj_voice = torch.randn((self.embed_dim, self.n_bands * 2), generator=gen, dtype=torch.float32)

    def cochlear_envelope(self, pcm: Tensor) -> Tensor:
        """Compute 24-band overlapping ERB constant-Q cochlear envelope (zero blind spots)."""
        x = pcm.detach().float().reshape(self.frame_samples)
        spec = torch.fft.rfft(x * self._hann, n=self.frame_samples)
        mag2 = (spec.abs() * self._fft_norm) ** 2
        band_pow = self._erb_fb @ mag2
        return torch.sqrt(band_pow + 1e-12)

    def process_tick(
        self,
        *,
        speaker_pcm: Optional[Tensor],
        g_spk: bool,
        aec_mic_pcm: Optional[Tensor] = None,
        speaker_hw_operational: bool = True,
        internal_thought_vec: Optional[Tensor] = None,
        tick: int = 0,
    ) -> AuditoryTickOutput:
        """Mix 22 ms virtual sidetone + AEC-cleaned mic, run Crus I/II filter & classify agency."""
        zeros = torch.zeros((self.frame_samples,), dtype=torch.float32)
        cmd_pcm = speaker_pcm.detach().float().reshape(self.frame_samples) if (g_spk and speaker_pcm is not None) else zeros
        tx_pcm = cmd_pcm if (g_spk and speaker_hw_operational) else zeros

        # Exact sample-accurate 22 ms virtual speaker-to-ear tee (0.0 during silent thought)
        stream = torch.cat([self._sidetone_fifo, tx_pcm], dim=0)
        delayed_sidetone = stream[: self.frame_samples].clone()
        self._sidetone_fifo = stream[self.frame_samples :].clone()

        mic_pcm = aec_mic_pcm.detach().float().reshape(self.frame_samples) if aec_mic_pcm is not None else zeros
        ear_pcm = delayed_sidetone + mic_pcm

        # Maintain 300 ms causal self-emission history & strip delayed linear room echo
        # strictly for agency classification (leaves ear_pcm / env_24 / attenuated_24 untouched).
        b_sz = self.frame_samples
        tx_search = torch.cat([self._tx_hist_pcm[b_sz:], tx_pcm], dim=0)
        self._tx_hist_pcm = tx_search
        mic_agency_pcm = mic_pcm
        mic_e = float((mic_pcm * mic_pcm).sum().item())
        tx_e = float((tx_search * tx_search).sum().item())
        if mic_e > 1e-7 and tx_e > 1e-7:
            mic_res = mic_pcm.clone()
            n_hist = int(tx_search.numel())
            n_fft = 1
            while n_fft < (n_hist + b_sz):
                n_fft <<= 1
            tx_rev_fft = torch.fft.rfft(tx_search.flip(0), n=n_fft)
            win_e = torch.nn.functional.conv1d(
                (tx_search * tx_search).view(1, 1, -1),
                torch.ones((1, 1, b_sz), dtype=torch.float32),
            ).reshape(-1)
            n_lags = int(win_e.numel())
            mic_rms = math.sqrt(mic_e)
            for _ in range(4):
                res_e = float((mic_res * mic_res).sum().item())
                if res_e <= 1e-6:
                    break
                r_fft = torch.fft.rfft(mic_res, n=n_fft)
                cc_all = torch.fft.irfft(r_fft * tx_rev_fft, n=n_fft)
                # Lag k matches tx_search[k : k + b_sz] at reverse-conv index (n_hist - 1 - k).
                dots = cc_all[n_hist - 1 - torch.arange(n_lags, dtype=torch.long)]
                scores = (dots * dots) / (win_e + 1e-8)
                best_k = int(scores.argmax().item())
                we_k = float(win_e[best_k].item())
                if we_k <= 1e-8:
                    break
                gain = max(-1.10, min(1.10, float(dots[best_k].item()) / (we_k + 1e-8)))
                if abs(gain) * math.sqrt(we_k) <= 0.02 * mic_rms:
                    break
                mic_res = mic_res - gain * tx_search[best_k : best_k + b_sz]
            mic_agency_pcm = mic_res

        env_24 = self.cochlear_envelope(ear_pcm)
        cd_env_24 = self.cochlear_envelope(cmd_pcm) if g_spk else torch.zeros((self.n_bands,), dtype=torch.float32)
        y_hat_self = self.crus_filter.step_predict(cd_env_24)

        residual = torch.clamp_min(env_24 - y_hat_self, 0.0)
        res_norm = float(residual.norm().item())
        eps = 1e-6
        geom = math.exp(float(torch.log(residual + eps).mean().item()))
        arith = float(residual.mean().item()) + eps
        sfm = geom / arith

        # Broadband stationary room noise updates ambient mask & drives Lombard boost (no false barge-in!)
        if res_norm > 0.015 and sfm > 0.62:
            self.ambient_noise_24 = 0.70 * self.ambient_noise_24 + 0.30 * residual
        else:
            self.ambient_noise_24 = 0.96 * self.ambient_noise_24

        lombard_boost = min(0.55, 0.85 * math.log1p(float(self.ambient_noise_24.norm().item()) / 0.03))
        voice_excess = torch.clamp_min(residual - 1.15 * self.ambient_noise_24, 0.0)
        if mic_agency_pcm is not mic_pcm:
            ag_env_24 = self.cochlear_envelope(delayed_sidetone + mic_agency_pcm)
            ag_res = torch.clamp_min(ag_env_24 - y_hat_self, 0.0)
            ag_geom = math.exp(float(torch.log(ag_res + eps).mean().item()))
            ag_arith = float(ag_res.mean().item()) + eps
            ag_sfm = ag_geom / ag_arith
            ag_excess = torch.clamp_min(ag_res - 1.15 * self.ambient_noise_24, 0.0)
            has_external_voice = (float(ag_excess.norm().item()) > 0.035) and (ag_sfm <= 0.62)
        else:
            has_external_voice = (float(voice_excess.norm().item()) > 0.035) and (sfm <= 0.62)
        expecting_sidetone = float(y_hat_self.norm().item()) > 0.025

        question: Optional[EpistemicQuestion] = None
        barge_in = False
        if has_external_voice:
            source_tag = SourceTag.OTHER_AGENT
            barge_in = bool(g_spk or expecting_sidetone)
        elif expecting_sidetone:
            if float(env_24.norm().item()) < 0.15 * float(y_hat_self.norm().item()):
                source_tag = SourceTag.VOCAL_ACTUATOR_FAULT
                question = EpistemicQuestion(
                    why_syndrome="vocal_actuator_fault",
                    what_anchor="virtual_sidetone_loop",
                    where_area=26,  # canonical vM1_vocal (was legacy 44=LEC!)
                    sigma_bilat=1.0,
                    tick=int(tick),
                )
            else:
                source_tag = SourceTag.SELF_VOCAL
                self.crus_filter.adapt_nlms(env_24)
        elif internal_thought_vec is not None and float(internal_thought_vec.norm().item()) > 1e-3:
            source_tag = SourceTag.SELF_INNER
        else:
            source_tag = SourceTag.QUIET_ROOM

        # Partial Eliades & Wang attenuation (0.35x, never complete erasure of self-hearing!)
        attenuated_24 = torch.clamp_min(
            env_24 - (1.0 - self.spec.sidetone_attenuation_gain) * y_hat_self, 0.0
        )

        # Asymmetric bilateral streams: H_L (25 ms gamma) vs H_R (200 ms theta prosody/voiceprint)
        delta_env = env_24 - self._prev_env
        self._prev_env = env_24.clone()
        self._theta_ring = torch.roll(self._theta_ring, shifts=1, dims=0)
        self._theta_ring[0] = env_24
        slow_env = self._theta_ring.mean(dim=0)
        theta_mod = self._theta_ring.std(dim=0, unbiased=False)

        hl_feat = torch.cat([attenuated_24, delta_env], dim=0)
        hr_feat = torch.cat([slow_env, theta_mod], dim=0)
        spinors_hl = _project_to_subunit_spinors(hl_feat, self._proj_hl)
        spinors_hr = _project_to_subunit_spinors(hr_feat, self._proj_hr)

        # Voiceprint cue based on external voice excess if present else attenuated envelope
        cue_src = voice_excess if has_external_voice else slow_env
        cue_ratio = cue_src / cue_src.norm().clamp_min(1e-6)
        raw_voice = self._proj_voice @ torch.cat([cue_ratio, theta_mod / theta_mod.norm().clamp_min(1e-6)], dim=0)
        v_norm = float(raw_voice.norm().item())
        voice_cue = raw_voice / v_norm if v_norm > 1e-6 else torch.zeros((self.embed_dim,), dtype=torch.float32)

        # Endogenous ~5 Hz theta syllable-onset reset
        cur_norm = float(env_24.norm().item())
        self._ticks_since_reset += 1
        theta_reset = False
        if (cur_norm - self._prev_norm) > 0.04 and self._ticks_since_reset >= 5:
            theta_reset = True
            self._ticks_since_reset = 0
        self._prev_norm = cur_norm

        return AuditoryTickOutput(
            ear_pcm=ear_pcm,
            delayed_sidetone_pcm=delayed_sidetone,
            cochlear_env_24=env_24,
            attenuated_cochlear_24=attenuated_24,
            predicted_self_24=y_hat_self,
            spinors_hl_32x4=spinors_hl,
            spinors_hr_32x4=spinors_hr,
            voice_cue_128=voice_cue,
            source_tag=source_tag,
            barge_in_stn_brake=barge_in,
            theta_syllable_reset=theta_reset,
            lombard_boost=lombard_boost,
            spectral_flatness=sfm,
            question=question,
        )


@dataclass(frozen=True)
class VisualTickOutput:
    gaze_xy: Tuple[float, float]
    fovea_rgb: Tensor
    spinors_ventral_32x4: Tensor
    spinors_dorsal_16x4: Tensor
    face_object_vec_128: Tensor
    gaze_jacobian_24x2: Tensor


class SCFoveatedCameraEyes:
    """Superior-Colliculus-steered 256 px foveated camera (ventral what + dorsal where/when)."""

    def __init__(self, crop_px: int = 256, embed_dim: int = 128, seed: int = 909) -> None:
        self.crop_px = int(crop_px)
        self.embed_dim = int(embed_dim)
        self.gaze_xy: Tuple[float, float] = (0.0, 0.0)
        self._prev_small: Optional[Tensor] = None
        gen = torch.Generator(device="cpu").manual_seed(seed)
        # Compact 4x4x3 (48-D) foveal grid + 48-D motion/dorsal summary
        self._proj_ventral = torch.randn((32 * 4, 48), generator=gen, dtype=torch.float32) * 0.25
        self._proj_dorsal = torch.randn((16 * 4, 48), generator=gen, dtype=torch.float32) * 0.25
        self._proj_embed = torch.randn((self.embed_dim, 48), generator=gen, dtype=torch.float32)
        self._proj_jac = torch.randn((24, 48), generator=gen, dtype=torch.float32) * 0.25

    def _extract_fovea(self, frame_rgb: Tensor, gaze_xy: Tuple[float, float]) -> Tensor:
        """Sub-pixel foveal aperture via grid_sample mapping [-1, 1] smoothly onto valid pan margin."""
        chw = frame_rgb.permute(2, 0, 1).unsqueeze(0).float()
        fov_scale = 0.55  # 55% foveal zoom aperture leaves continuous pan margin on all frame sizes
        pan = 1.0 - fov_scale
        cx = pan * max(-1.0, min(1.0, float(gaze_xy[0])))
        cy = pan * max(-1.0, min(1.0, float(gaze_xy[1])))
        out_sz = max(32, min(self.crop_px, 256))
        gy = torch.linspace(cy - fov_scale, cy + fov_scale, out_sz, dtype=torch.float32)
        gx = torch.linspace(cx - fov_scale, cx + fov_scale, out_sz, dtype=torch.float32)
        grid = torch.stack(
            [gx.unsqueeze(0).expand(out_sz, out_sz), gy.unsqueeze(1).expand(out_sz, out_sz)],
            dim=-1,
        ).unsqueeze(0)
        crop = torch.nn.functional.grid_sample(
            chw, grid, mode="bilinear", padding_mode="border", align_corners=True
        )
        return crop.squeeze(0).permute(1, 2, 0).contiguous()

    def _grid48(self, rgb_hwc: Tensor) -> Tensor:
        chw = rgb_hwc.permute(2, 0, 1).unsqueeze(0)
        small = torch.nn.functional.adaptive_avg_pool2d(chw, (4, 4)).squeeze(0)
        return small.reshape(48)

    def observe(
        self,
        frame_rgb: Tensor,
        *,
        pointing_hint_xy: Optional[Tuple[float, float]] = None,
        saccade_enabled: bool = True,
    ) -> VisualTickOutput:
        frame = torch.clamp(frame_rgb.detach().to(device=self._proj_ventral.device, dtype=torch.float32), 0.0, 1.0)
        if frame.dim() != 3 or frame.shape[2] != 3:
            raise ValueError(f"Expected (H, W, 3) RGB frame, got {tuple(frame.shape)}.")

        # Peripheral motion / luminance salience steers SC saccades
        luma = frame.mean(dim=-1)
        chw_l = luma.unsqueeze(0).unsqueeze(0)
        small_l = torch.nn.functional.adaptive_avg_pool2d(chw_l, (8, 8)).squeeze()
        motion = (small_l - self._prev_small).abs() if self._prev_small is not None else torch.zeros_like(small_l)
        self._prev_small = small_l.clone()

        if saccade_enabled:
            if pointing_hint_xy is not None:
                tx = max(-1.0, min(1.0, float(pointing_hint_xy[0])))
                ty = max(-1.0, min(1.0, float(pointing_hint_xy[1])))
                self.gaze_xy = (0.3 * self.gaze_xy[0] + 0.7 * tx, 0.3 * self.gaze_xy[1] + 0.7 * ty)
            else:
                sal = small_l + 2.0 * motion
                if float(sal.max().item()) > 0.05:
                    flat_i = int(sal.reshape(-1).argmax().item())
                    py, px = divmod(flat_i, 8)
                    tx = (px / 3.5) - 1.0
                    ty = (py / 3.5) - 1.0
                    self.gaze_xy = (0.5 * self.gaze_xy[0] + 0.5 * tx, 0.5 * self.gaze_xy[1] + 0.5 * ty)

        fovea = self._extract_fovea(frame, self.gaze_xy)
        feat48 = self._grid48(fovea)
        centered = feat48 - feat48.mean()

        # Motion/pointing dorsal vector
        dorsal_feat = torch.nn.functional.interpolate(
            motion.unsqueeze(0).unsqueeze(0), size=(4, 4), mode="bilinear", align_corners=False
        ).reshape(16).repeat(3)

        # Finite-difference gaze Jacobian (24 x 2) quantifying sensory controllability of saccades
        eps = 0.08
        x_hi = min(1.0, self.gaze_xy[0] + eps)
        x_lo = max(-1.0, self.gaze_xy[0] - eps)
        y_hi = min(1.0, self.gaze_xy[1] + eps)
        y_lo = max(-1.0, self.gaze_xy[1] - eps)
        gx_p = self._grid48(self._extract_fovea(frame, (x_hi, self.gaze_xy[1])))
        gx_m = self._grid48(self._extract_fovea(frame, (x_lo, self.gaze_xy[1])))
        gy_p = self._grid48(self._extract_fovea(frame, (self.gaze_xy[0], y_hi)))
        gy_m = self._grid48(self._extract_fovea(frame, (self.gaze_xy[0], y_lo)))
        dx = self._proj_jac @ ((gx_p - gx_m) / max(1e-6, x_hi - x_lo))
        dy = self._proj_jac @ ((gy_p - gy_m) / max(1e-6, y_hi - y_lo))
        gaze_jac = torch.stack([dx, dy], dim=-1)

        spin_v = _project_to_subunit_spinors(centered, self._proj_ventral)
        spin_d = _project_to_subunit_spinors(dorsal_feat, self._proj_dorsal)

        raw_emb = self._proj_embed @ centered
        en = float(raw_emb.norm().item())
        emb_128 = raw_emb / en if en > 1e-6 else torch.zeros((self.embed_dim,), dtype=torch.float32)

        return VisualTickOutput(
            gaze_xy=self.gaze_xy,
            fovea_rgb=fovea,
            spinors_ventral_32x4=spin_v,
            spinors_dorsal_16x4=spin_d,
            face_object_vec_128=emb_128,
            gaze_jacobian_24x2=gaze_jac,
        )


class VirtualMotorEfferenceBus:
    """Compact 50M-ceiling efference bus combining 12-DOF voice, 2-DOF SC gaze & +v/-v probes."""

    def __init__(self, vocal_controls: Tuple[str, ...] = CANONICAL_VOCAL_TRACT_12DOF) -> None:
        self.vocal_controls = vocal_controls
        self.last_vocal_cmd = torch.zeros((12,), dtype=torch.float32)
        self.last_gaze_cmd = torch.zeros((2,), dtype=torch.float32)

    @staticmethod
    def unconfound_drift_vs_gradient(obs_plus_v: float, obs_minus_v: float) -> Tuple[float, float]:
        """Symmetric +v / -v active probe separating temporal drift from spatial gradient."""
        d_plus = float(obs_plus_v)
        d_minus = float(obs_minus_v)
        return 0.5 * (d_plus + d_minus), 0.5 * (d_plus - d_minus)

    @staticmethod
    def build_joint_jacobian(vocal_jac_24x12: Tensor, gaze_jac_24x2: Tensor) -> Tensor:
        """Assemble block-diagonal (48, 14) sensorimotor empowerment Jacobian."""
        jv = vocal_jac_24x12.detach().float().reshape(24, 12)
        jg = gaze_jac_24x2.detach().float().reshape(24, 2)
        out = torch.zeros((48, 14), dtype=torch.float32)
        out[:24, :12] = jv
        out[24:, 12:] = jg
        return out
