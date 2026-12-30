# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Bilateral H_L/H_R controller, true 16D Sigma_bilat syndrome, 64-ch OpAL*/STN & orthant window."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import torch
from torch import Tensor

from mote.callosum import CallosumSeqLock, CallosumSnapshot, EpistemicQuestion
from mote.motivation import NeuromodulatorOutput, ToriMotivationalHomeostat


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
    """Zero-SFU 1:2:3:4 quaternion Chebyshev harmonic chord concatenated into 16D."""
    flat = q.float().reshape(-1, 4)
    t1 = flat
    t2 = qmul_t(flat, flat)
    t3 = qmul_t(t2, flat)
    t4 = qmul_t(t2, t2)
    return torch.cat([t1, t2, t3, t4], dim=-1)  # (N, 16)


def su2_orthant_bitmask(q: Tensor) -> int:
    """Compute 16-bit occupancy mask across {+1,-1}^4 Clifford-torus orthants."""
    flat = q.detach().float().reshape(-1, 4)
    signs = (flat >= 0.0).to(torch.int64)
    idx = (signs[:, 0] << 3) | (signs[:, 1] << 2) | (signs[:, 2] << 1) | signs[:, 3]
    mask = 0
    for i in torch.unique(idx).tolist():
        mask |= 1 << int(i)
    return mask


def bilateral_16d_syndrome(x_left_16: Tensor, x_right_16: Tensor) -> Tuple[float, Tensor, Tensor]:
    """Complementary (a_L, +a_R) / (a_L, -a_R) fold-back & 16D cross-hemisphere syndrome."""
    xl = x_left_16.detach().float()
    xr = x_right_16.detach().float()
    x_plus = torch.cat([xl, xr], dim=-1)
    x_minus = torch.cat([xl, -xr], dim=-1)
    sigma = float((xl - xr).norm().item())
    return sigma, x_plus, x_minus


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
        self.tick: int = 0
        # Decaying recency window (prevents permanent 0xFFFF saturation)
        self._orthant_window: Deque[int] = deque(maxlen=max(1, int(orthant_window_ticks)))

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
        pred_error: float = 0.0,
        action_made_progress: bool = True,
        awake_bf16_utilization: float = 0.0,
        social_interaction: float = 0.0,
        human_speaking: bool = False,
        entity_verified: bool = False,
    ) -> BilateralStepResult:
        self.tick += 1

        if self.use_cuda and self.stream_l is not None and self.stream_r is not None:
            with torch.cuda.stream(self.stream_l):
                l16 = chebyshev_harmonic_chord_16d(state_left.to(self.dev_l)).mean(dim=0)
            with torch.cuda.stream(self.stream_r):
                r16 = chebyshev_harmonic_chord_16d(state_right.to(self.dev_r)).mean(dim=0)
            self.stream_l.synchronize()
            self.stream_r.synchronize()
            l16_cpu = l16.cpu()
            r16_cpu = r16.cpu()
            q_comb = torch.cat(
                [state_left.detach().cpu().reshape(-1, 4), state_right.detach().cpu().reshape(-1, 4)],
                dim=0,
            )
        else:
            l16_cpu = chebyshev_harmonic_chord_16d(state_left).mean(dim=0)
            r16_cpu = chebyshev_harmonic_chord_16d(state_right).mean(dim=0)
            q_comb = torch.cat(
                [state_left.detach().float().reshape(-1, 4), state_right.detach().float().reshape(-1, 4)],
                dim=0,
            )

        # True 16D harmonic chord syndrome (catches higher-harmonic zero-mean phase divergence!)
        sigma, _, _ = bilateral_16d_syndrome(l16_cpu, r16_cpu)
        chord_vec = 0.5 * (l16_cpu[:4] + r16_cpu[:4])
        chord_norm = float(chord_vec.norm().item())
        if chord_norm > 1e-8:
            chord_u = tuple(float(x) for x in (chord_vec / chord_norm).tolist())
        else:
            chord_u = (1.0, 0.0, 0.0, 0.0)

        cos_lr = float((l16_cpu * r16_cpu).sum().item()) / max(
            1e-8, float(l16_cpu.norm().item() * r16_cpu.norm().item())
        )
        e_cons = 0.5 * (1.0 + max(-1.0, min(1.0, cos_lr)))
        e_diss = 1.0 - e_cons

        self._orthant_window.append(su2_orthant_bitmask(q_comb))
        omask = self._window_orthant_mask()

        nm = self.homeostat.step(
            dt=dt,
            area_idx=area_idx,
            pred_error=pred_error,
            sigma_bilat=sigma,
            action_made_progress=action_made_progress,
            awake_bf16_utilization=awake_bf16_utilization,
            social_interaction=social_interaction,
            human_speaking=human_speaking,
            entity_verified=entity_verified,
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
        )
