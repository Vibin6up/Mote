# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Bilateral H_L/H_R controller, true 16D Sigma_bilat syndrome, 64-ch OpAL*/STN & orthant window."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional, Tuple

import torch
from torch import Tensor

from mote.callosum import (
    CallosumSeqLock,
    CallosumSnapshot,
    EpistemicQuestion,
    FanoCallosalFrameSync,
    octonion_associator,
)
from mote.motivation import NeuromodulatorOutput, ToriMotivationalHomeostat
from mote.witness_jspace import lee_yang_callosal_commitment_split


def qmul_t(a: Tensor, b: Tensor) -> Tensor:
    ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return torch.stack(
        [
            ax * bx - ay * by - az * bz - aw * bw,
            ax * by + ay * bx + az * bw - aw * bz,
            ax * bz - ay * bw + az * bx + aw * by,
            ax * bw + ay * bz - az * by + aw * bx,
        ],
        dim=-1,
    )


def chebyshev_harmonic_chord_16d(q: Tensor) -> Tensor:
    """Zero-SFU 1:2:3:4 quaternion Chebyshev harmonic chord over unit SU(2) carriers (||X||_16 == 2.0)."""
    flat = q.float().reshape(-1, 4)
    # Normalize each spinor onto the unit S^3 phase carrier so sub-unit Phi never skews Sigma_bilat!
    flat = flat / flat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    t1 = flat
    t2 = qmul_t(flat, flat)
    t3 = qmul_t(t2, flat)
    t4 = qmul_t(t2, t2)
    return torch.cat([t1, t2, t3, t4], dim=-1)  # (N, 16)


def su2_orthant_bitmask(q: Tensor) -> int:
    """Compute 16-bit occupancy mask across {+1,-1}^4 Clifford-torus orthants (no torch.unique sync)."""
    flat = q.detach().float().reshape(-1, 4)
    if flat.shape[0] == 0:
        return 0
    signs = (flat >= 0.0).to(torch.int64)
    idx = (signs[:, 0] << 3) | (signs[:, 1] << 2) | (signs[:, 2] << 1) | signs[:, 3]
    present = torch.zeros((16,), dtype=torch.int64, device=flat.device)
    present.scatter_(0, idx, 1)
    bits = 1 << torch.arange(16, dtype=torch.int64, device=flat.device)
    return int((present * bits).sum().item())


def bilateral_16d_syndrome(x_left_16: Tensor, x_right_16: Tensor) -> Tuple[float, Tensor, Tensor]:
    """Complementary (a_L, +a_R) / (a_L, -a_R) fold-back & 16D cross-hemisphere syndrome."""
    xl = x_left_16.detach().float()
    xr = x_right_16.detach().float()
    x_plus = torch.cat([xl, xr], dim=-1)
    x_minus = torch.cat([xl, -xr], dim=-1)
    sigma = float((xl - xr).norm().item())
    return sigma, x_plus, x_minus


def transverse_born_steer(p_born: Tensor | float, steer_bias: Tensor | float) -> Dict[str, Tensor]:
    """Born-marginal-preserving transverse Y-steering peaking at Phi = 0.5 equator slack.

    Enforces |delta| <= min(p, 1 - p), giving 0 override at reflex poles {0, 1} and
    unique global peak slack 0.5 at p = 0.5 while preserving marginal 0.5*(p_y1 + p_y0) == p.
    """
    p = p_born.clamp(0.0, 1.0) if isinstance(p_born, Tensor) else torch.tensor(float(p_born), dtype=torch.float64).clamp(0.0, 1.0)
    slack = torch.minimum(p, 1.0 - p)
    bias = torch.clamp(torch.as_tensor(steer_bias, dtype=p.dtype, device=p.device), -1.0, 1.0)
    delta = bias * slack
    p_y1 = p + delta
    p_y0 = p - delta
    return {
        "p_born": p,
        "slack": slack,
        "delta": delta,
        "p_y1": p_y1,
        "p_y0": p_y0,
        "marginal": 0.5 * (p_y1 + p_y0),
    }


def transverse_steering_cmi_bits(p_y1: float, p_y0: float) -> float:
    """Binary conditional mutual information I(X : Y | S) in bits under uniform transverse Y."""
    a = max(0.0, min(1.0, float(p_y1)))
    b = max(0.0, min(1.0, float(p_y0)))
    if a == b:
        return 0.0
    px1 = 0.5 * (a + b)
    px0 = 1.0 - px1
    terms = [
        (0.5 * a, a / px1 if px1 > 0.0 else 0.0),
        (0.5 * (1.0 - a), (1.0 - a) / px0 if px0 > 0.0 else 0.0),
        (0.5 * b, b / px1 if px1 > 0.0 else 0.0),
        (0.5 * (1.0 - b), (1.0 - b) / px0 if px0 > 0.0 else 0.0),
    ]
    return float(sum(p * math.log2(r) for p, r in terms if p > 0.0 and r > 0.0))


def associator_gnw_ignition(
    hl_oct8: Tensor,
    hr_oct8: Tensor,
    thalamus_oct8: Tensor,
    threshold: float = 0.25,
) -> Dict[str, object]:
    """3-party octonionic associator GNW ignition cut [H_L, H_R, Thalamus].

    Vanishes identically on any 2-body / associative quaternionic slice; equals
    2 |sin theta_ab| ||c_perp|| on transverse 3-party collisions.
    """
    assoc = octonion_associator(hl_oct8, hr_oct8, thalamus_oct8)
    assoc_norm = assoc.norm(dim=-1)
    return {
        "associator": assoc,
        "associator_norm": assoc_norm,
        "gnw_ignited": assoc_norm >= float(threshold),
        "threshold": float(threshold),
    }


@dataclass
class J3OctQutritState:
    """Hermitian 3x3 octonionic qutrit state J_3(O) over (Accept=0, Reject=1, Abstain=2)."""

    diag: Tensor
    x12: Tensor
    x23: Tensor
    x13: Tensor

    def __post_init__(self) -> None:
        self.diag = self.diag.reshape(3)
        self.x12 = self.x12.reshape(8)
        self.x23 = self.x23.reshape(8)
        self.x13 = self.x13.reshape(8)

    def negate_rank2(self, ruled_out_idx: int) -> "J3OctQutritState":
        """Idempotent rank-2 coherent negation I_3 - Pi_k preserving opposite 8D face."""
        k = int(ruled_out_idx)
        if k not in (0, 1, 2):
            raise ValueError(f"ruled_out_idx must be in {{0, 1, 2}}, got {k}")
        d = self.diag.clone()
        d[k] = 0.0
        z8 = torch.zeros_like(self.x12)
        if k == 0:
            return J3OctQutritState(diag=d, x12=z8, x23=self.x23.clone(), x13=torch.zeros_like(self.x13))
        if k == 1:
            return J3OctQutritState(diag=d, x12=z8, x23=torch.zeros_like(self.x23), x13=self.x13.clone())
        return J3OctQutritState(diag=d, x12=self.x12.clone(), x23=torch.zeros_like(self.x23), x13=torch.zeros_like(self.x13))

    def project_rank1(self, keep_idx: int) -> "J3OctQutritState":
        """Sharp rank-1 projection erasing all three off-diagonal 8D coherences."""
        k = int(keep_idx)
        if k not in (0, 1, 2):
            raise ValueError(f"keep_idx must be in {{0, 1, 2}}, got {k}")
        d = torch.zeros_like(self.diag)
        d[k] = self.diag[k]
        return J3OctQutritState(
            diag=d,
            x12=torch.zeros_like(self.x12),
            x23=torch.zeros_like(self.x23),
            x13=torch.zeros_like(self.x13),
        )

    def coherence_norm_sq(self) -> float:
        return float(((self.x12 * self.x12).sum() + (self.x23 * self.x23).sum() + (self.x13 * self.x13).sum()).item())


class TopographicOpAL64:
    """64-area topographic OpAL* (D1 Go / D2 No-Go) + STN Hyperdirect brake."""

    def __init__(self, n_areas: int = 64, device: torch.device | str = "cpu") -> None:
        self.n_areas = int(n_areas)
        self.device = torch.device(device)
        self.d1_go = torch.full((self.n_areas,), 1.0, dtype=torch.float32, device=self.device)
        self.d2_nogo = torch.full((self.n_areas,), 1.0, dtype=torch.float32, device=self.device)
        self.stn_brake = torch.zeros((self.n_areas,), dtype=torch.float32, device=self.device)

    def set_stn_brake(self, area_idx: int, level: float) -> None:
        self.stn_brake[int(area_idx) % self.n_areas] = max(0.0, min(1.0, float(level)))

    def gate_areas(self, raw_drive: Tensor, da: float, beta_inv_temp: float = 1.5) -> Tensor:
        net = (self.d1_go * (1.0 + 0.5 * da)) - (self.d2_nogo * (1.0 - 0.5 * da))
        open_prob = torch.sigmoid(beta_inv_temp * net)
        return raw_drive * open_prob * (1.0 - self.stn_brake)

    def update_from_rpe(self, area_idx: int, rpe: float, lr: float = 0.08) -> None:
        idx = int(area_idx) % self.n_areas
        if rpe >= 0.0:
            self.d1_go[idx] = torch.clamp(self.d1_go[idx] + lr * rpe, 0.05, 6.0)
        else:
            self.d2_nogo[idx] = torch.clamp(self.d2_nogo[idx] - lr * rpe, 0.05, 6.0)

    def relax_toward_baseline(self, rate: float = 0.22, area_idx: Optional[int] = None) -> None:
        """Relax either a single stuck cortical area (scoped reset) or all areas toward baseline."""
        r = max(0.0, min(1.0, float(rate)))
        if area_idx is not None:
            idx = int(area_idx) % self.n_areas
            self.d1_go[idx] = (1.0 - r) * self.d1_go[idx] + r * 1.0
            self.d2_nogo[idx] = (1.0 - r) * self.d2_nogo[idx] + r * 1.0
        else:
            self.d1_go = (1.0 - r) * self.d1_go + r * 1.0
            self.d2_nogo = (1.0 - r) * self.d2_nogo + r * 1.0


@dataclass
class BilateralStepResult:
    snapshot: CallosumSnapshot
    sigma_bilat: float
    orthant_mask: int
    orthant_count: int
    question: Optional[EpistemicQuestion]
    neuromod: NeuromodulatorOutput
    ahp_reset_fired: bool
    lee_yang_parity_gap: float = 0.0
    chord_left_16: Optional[Tensor] = None


class BilateralHemisphereController:
    """Dual-stream H_L (d_L=5/64) <-> H_R (d_R=0.0) executive with binary 64 B CallosumSeqLock."""

    def __init__(
        self,
        *,
        d_left: float = 5.0 / 64.0,
        d_right: float = 0.0,
        syndrome_threshold: float = 0.15,
        orthant_window_ticks: int = 64,
        device_left: str = "cuda:0",
        device_right: str = "cuda:0",
    ) -> None:
        self.d_left = float(d_left)
        self.d_right = float(d_right)
        self.syndrome_threshold = float(syndrome_threshold)
        self.use_cuda = torch.cuda.is_available() and device_left.startswith("cuda")
        self.dev_l = torch.device(device_left if self.use_cuda else "cpu")
        self.dev_r = torch.device(device_right if self.use_cuda else "cpu")

        self.stream_l = torch.cuda.Stream(device=self.dev_l) if self.use_cuda else None
        self.stream_r = torch.cuda.Stream(device=self.dev_r) if self.use_cuda else None

        self.seqlock = CallosumSeqLock(pin_memory=self.use_cuda)
        self.opal = TopographicOpAL64(n_areas=64, device="cpu")
        self.homeostat = ToriMotivationalHomeostat()
        self.fano_sync = FanoCallosalFrameSync()
        self.tick: int = 0
        # Decaying recency window (prevents permanent 0xFFFF saturation)
        self._orthant_window: Deque[int] = deque(maxlen=max(1, int(orthant_window_ticks)))

    def sync_fano_seeds(
        self,
        e1: Optional[Tensor] = None,
        e2: Optional[Tensor] = None,
        e4: Optional[Tensor] = None,
    ) -> Dict[str, object]:
        """Pack 3 orthogonal Fano seeds (H_L), unpack into 7 signed axes (H_R), and check Killing metric."""
        eye8 = torch.eye(8, dtype=torch.float64)
        s1 = eye8[1] if e1 is None else e1.detach().to(dtype=torch.float64, device="cpu")
        s2 = eye8[2] if e2 is None else e2.detach().to(dtype=torch.float64, device="cpu")
        s4 = eye8[4] if e4 is None else e4.detach().to(dtype=torch.float64, device="cpu")
        pkt = self.fano_sync.pack_seed_packet(s1, s2, s4, tick=self.tick)
        frame, rx_tick = self.fano_sync.unpack_seed_packet(pkt)
        u_probe = frame[0] + 0.5 * frame[2] - 0.3 * frame[5]
        v_probe = 0.4 * frame[1] + frame[3] + 0.7 * frame[6]
        check = self.fano_sync.verify_killing_metric(u_probe, v_probe, frame_7x8=frame)
        check["packet_bytes"] = len(pkt)
        check["rx_tick"] = rx_tick
        check["frame_7x8"] = frame
        return check

    def steer_transverse_born(self, p_born: Tensor | float, steer_bias: Tensor | float) -> Dict[str, Tensor]:
        return transverse_born_steer(p_born, steer_bias)

    def evaluate_gnw_associator(
        self,
        hl_oct8: Tensor,
        hr_oct8: Tensor,
        thalamus_oct8: Tensor,
        threshold: float = 0.25,
    ) -> Dict[str, object]:
        return associator_gnw_ignition(hl_oct8, hr_oct8, thalamus_oct8, threshold=threshold)

    def hemispheric_d_base(self, base_d: float = 0.5) -> Tuple[float, float]:
        """Return asymmetric dissipation parameters (H_L = base + d_left, H_R = base + d_right)."""
        return float(base_d + self.d_left), float(base_d + self.d_right)

    def _window_orthant_mask(self) -> int:
        mask = 0
        for m in self._orthant_window:
            mask |= m
        return mask

    def step(
        self,
        state_left: Tensor,
        state_right: Tensor,
        *,
        dt: float = 0.025,
        area_idx: int = 0,
        bucket_id: Optional[int] = None,
        pred_error: float = 0.0,
        stim_energy: float = 1.0,
        action_made_progress: bool = True,
        awake_bf16_utilization: float = 0.0,
        atp_burn_rate: float = 0.02,
        env_temp_c: Optional[float] = None,
        unconsolidated_load: float = 0.0,
        social_interaction: float = 0.0,
        human_speaking: bool = False,
        entity_verified: bool = False,
        vocal_gaze_jacobian: Optional[Tensor] = None,
        candidate_probs: Optional[Tensor] = None,
        external_hr_chord_16: Optional[Tensor] = None,
    ) -> BilateralStepResult:
        self.tick += 1

        if self.use_cuda and self.stream_l is not None and self.stream_r is not None:
            with torch.cuda.stream(self.stream_l):
                l16 = chebyshev_harmonic_chord_16d(state_left.to(self.dev_l)).mean(dim=0)
            if external_hr_chord_16 is None:
                with torch.cuda.stream(self.stream_r):
                    r16 = chebyshev_harmonic_chord_16d(state_right.to(self.dev_r)).mean(dim=0)
                self.stream_r.synchronize()
                r16_cpu = r16.cpu()
            else:
                r16_cpu = external_hr_chord_16.detach().float().cpu().reshape(16)
            self.stream_l.synchronize()
            l16_cpu = l16.cpu()
            q_comb = (
                state_left.detach().cpu().reshape(-1, 4)
                if external_hr_chord_16 is not None
                else torch.cat(
                    [state_left.detach().cpu().reshape(-1, 4), state_right.detach().cpu().reshape(-1, 4)],
                    dim=0,
                )
            )
        else:
            l16_cpu = chebyshev_harmonic_chord_16d(state_left).mean(dim=0)
            if external_hr_chord_16 is not None:
                r16_cpu = external_hr_chord_16.detach().float().cpu().reshape(16)
                q_comb = state_left.detach().float().reshape(-1, 4)
            else:
                r16_cpu = chebyshev_harmonic_chord_16d(state_right).mean(dim=0)
                q_comb = torch.cat(
                    [state_left.detach().float().reshape(-1, 4), state_right.detach().float().reshape(-1, 4)],
                    dim=0,
                )

        # True 16D harmonic chord syndrome (catches higher-harmonic zero-mean phase divergence!)
        sigma, _, _ = bilateral_16d_syndrome(l16_cpu, r16_cpu)
        if not math.isfinite(sigma):
            sigma = 0.0
        ly_split = lee_yang_callosal_commitment_split(l16_cpu, r16_cpu)
        chord_vec = 0.5 * (l16_cpu[:4] + r16_cpu[:4])
        chord_norm = float(chord_vec.norm().item())
        if math.isfinite(chord_norm) and chord_norm > 1e-8:
            chord_u = tuple(float(x) for x in (chord_vec / chord_norm).tolist())
        else:
            chord_u = (1.0, 0.0, 0.0, 0.0)

        cos_lr = float((l16_cpu * r16_cpu).sum().item()) / max(
            1e-8, float(l16_cpu.norm().item() * r16_cpu.norm().item())
        )
        if not math.isfinite(cos_lr):
            cos_lr = 0.0
        e_cons = 0.5 * (1.0 + max(-1.0, min(1.0, cos_lr)))
        e_diss = 1.0 - e_cons

        mask_obs = su2_orthant_bitmask(q_comb)
        if external_hr_chord_16 is not None:
            mask_obs |= su2_orthant_bitmask(r16_cpu.reshape(4, 4))
        self._orthant_window.append(mask_obs)
        omask = self._window_orthant_mask()

        nm = self.homeostat.step(
            dt=dt,
            area_idx=area_idx,
            bucket_id=bucket_id,
            pred_error=pred_error,
            stim_energy=stim_energy,
            sigma_bilat=sigma,
            action_made_progress=action_made_progress,
            awake_bf16_utilization=awake_bf16_utilization,
            atp_burn_rate=atp_burn_rate,
            env_temp_c=env_temp_c,
            unconsolidated_load=unconsolidated_load,
            social_interaction=social_interaction,
            human_speaking=human_speaking,
            entity_verified=entity_verified,
            vocal_gaze_jacobian=vocal_gaze_jacobian,
            candidate_probs=candidate_probs,
        )
        ahp_reset = False
        if nm.loop_break_triggered:
            # Scoped reset: ONLY relaxes the stuck area, preserving the other 63 areas!
            self.opal.relax_toward_baseline(rate=0.22, area_idx=nm.loop_break_area_idx)
            ahp_reset = True

        self.opal.update_from_rpe(area_idx, nm.homeostatic_rpe)

        question: Optional[EpistemicQuestion] = None
        if sigma > self.syndrome_threshold:
            question = EpistemicQuestion(
                why_syndrome="bilateral_16d_divergence",
                what_anchor=f"area_{area_idx}_callosal_chord",
                where_area=int(area_idx),
                sigma_bilat=sigma,
                tick=self.tick,
            )

        urgency = max(0.0, min(1.0, nm.drive_potential / 3.0))
        # Use snapshot returned directly by publish() (never assert read_watch() != None!)
        snap = self.seqlock.publish(
            su2_chord=chord_u,
            sigma_bilat=sigma,
            orthant_mask=omask,
            helmholtz_consonance=e_cons,
            helmholtz_dissonance=e_diss,
            motivator_urgency=urgency,
            tick=self.tick,
        )

        return BilateralStepResult(
            snapshot=snap,
            sigma_bilat=sigma,
            orthant_mask=omask,
            orthant_count=int(omask.bit_count()),
            question=question,
            neuromod=nm,
            ahp_reset_fired=ahp_reset,
            lee_yang_parity_gap=float(ly_split["lee_yang_parity_gap"]),
            chord_left_16=l16_cpu.detach().clone(),
        )
