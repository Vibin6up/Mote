# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Live Phase-1 2-PC H_L <-> H_R bilateral cluster runner (Sprint B5 / Gate B-05).

Matches the verified Hardware Phase 1 topology in `docs/PHASE1_LIVE_HARDWARE_AUDIT.md`:
  - Channel 0 (Direct Wire A, `10.10.10.0/30`): 40 Hz `SU(2)` chords, `96 B` Fano 3->7 seed sync,
    `64 B` `CallosumSnapshot` frames, and `EpistemicQuestion` alerts.
  - Channel 1 (Switched Wire B, `192.168.4.0/22`): chunk-paced `2,560 B` quiescent Mote slabs
    and `2 MiB` cold CoW shadow extents honoring `tau_dwell >= 10` ticks.
  - Automatic single-PC fallback whenever `H_R` companion node is unreachable or drops.
"""

from __future__ import annotations

import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mote.bilateral import bilateral_16d_syndrome, chebyshev_harmonic_chord_16d
from mote.callosum import CallosumSeqLock, CallosumSnapshot, EpistemicQuestion, FanoCallosalFrameSync
from mote.column_engine import SparseMoteColumnPool
from mote.dream_node import ShadowDreamVerifierNode
from mote.fabric import DualSocketWhiteMatterFabric
from mote.slab_pager import detect_host_simd_isa
from mote.topology import DualChannelLanQoSSpec
from mote.tori import ToriAwakeTickReport, ToriMind

# Compact binary Channel-0 RPC envelopes (magic byte already checked by DualSocketWhiteMatterFabric):
#   cmd=1: FANO_SYNC   (96 B seed packet -> 16 B ack: status_u32, tick_u32, ortho_err_f32, lag_err_f32)
#   cmd=2: STEP_CHORD  (68 B req: tick_u32 + 16*f32 H_L chord -> 128 B resp: 16*f32 H_R chord + 64 B snap)
#   cmd=3: PING        (4 B req -> 4 B resp)
#   cmd=4: SHUTDOWN    (4 B req -> 4 B resp)
_CMD_FANO_SYNC = 1
_CMD_STEP_CHORD = 2
_CMD_PING = 3
_CMD_SHUTDOWN = 4

_CMD_HDR = struct.Struct("<I")
_FANO_ACK = struct.Struct("<IIff")
_CHORD_REQ = struct.Struct("<II16f")
_CHORD_RESP = struct.Struct("<I16fQ IHH 9f II I")  # 132 B fixed binary chord + 64 B snapshot


def _pack_chord_response(hr_chord_16: Tensor, snap: CallosumSnapshot) -> bytes:
    c16 = [float(x) for x in hr_chord_16.detach().float().cpu().reshape(16).tolist()]
    qw, qx, qy, qz = snap.su2_chord
    return _CHORD_RESP.pack(
        _CMD_STEP_CHORD,
        *c16,
        int(snap.seq),
        int(snap.tick) & 0xFFFFFFFF,
        int(snap.orthant_mask) & 0xFFFF,
        int(snap.orthant_count) & 0xFFFF,
        float(qw),
        float(qx),
        float(qy),
        float(qz),
        float(snap.sigma_bilat),
        float(snap.helmholtz_consonance),
        float(snap.helmholtz_dissonance),
        float(snap.motivator_urgency),
        0.0,
        int(snap.generation) & 0xFFFFFFFF,
        0,
        int(snap.crc32) & 0xFFFFFFFF,
    )


def _unpack_chord_response(payload: bytes) -> Tuple[Tensor, CallosumSnapshot]:
    vals = _CHORD_RESP.unpack(payload)
    if vals[0] != _CMD_STEP_CHORD:
        raise ValueError(f"Unexpected chord response cmd {vals[0]}")
    hr_16 = torch.tensor(vals[1:17], dtype=torch.float32)
    snap = CallosumSnapshot(
        seq=int(vals[17]),
        tick=int(vals[18]),
        orthant_mask=int(vals[19]),
        orthant_count=int(vals[20]),
        su2_chord=(float(vals[21]), float(vals[22]), float(vals[23]), float(vals[24])),
        sigma_bilat=float(vals[25]),
        helmholtz_consonance=float(vals[26]),
        helmholtz_dissonance=float(vals[27]),
        motivator_urgency=float(vals[28]),
        generation=int(vals[30]),
        crc32=int(vals[32]),
    )
    return hr_16, snap


@dataclass(frozen=True)
class Phase1ClusterConfig:
    ch0_host_hr: str = "10.10.10.2"
    ch1_host_hr: str = "192.168.4.49"
    ch0_port: int = 29_500
    ch1_port: int = 29_501
    link_gbps: float = 2.0
    hot_vram_reserve_bytes: int = 3_758_096_384  # ~3.5 GiB reserved per RTX 3090
    connect_timeout_s: float = 0.35

    @classmethod
    def for_loopback_test(cls) -> "Phase1ClusterConfig":
        return cls(
            ch0_host_hr="127.0.0.1",
            ch1_host_hr="127.0.0.1",
            ch0_port=0,
            ch1_port=0,
            link_gbps=2.0,
            connect_timeout_s=1.0,
        )

    def qos_spec(self) -> DualChannelLanQoSSpec:
        if self.link_gbps >= 5.0:
            return DualChannelLanQoSSpec()
        return DualChannelLanQoSSpec.for_phase1_dual_1gbps(direct_link_active=True)


class RightHemisphereCompanionService:
    """PC #2 companion service running H_R (d_R=0.0), Fano frame sync & ShadowDreamVerifierNode."""

    def __init__(
        self,
        cfg: Optional[Phase1ClusterConfig] = None,
        *,
        pool_capacity_motes: int = 256,
        device: str = "cpu",
    ) -> None:
        self.cfg = cfg or Phase1ClusterConfig.for_loopback_test()
        self.d_right: float = 0.0
        self.simd_isa: str = detect_host_simd_isa()
        self.device = torch.device(device)
        self.pool = SparseMoteColumnPool(n_motes=pool_capacity_motes, device=self.device)
        self.fano_sync = FanoCallosalFrameSync()
        self.seqlock = CallosumSeqLock(pin_memory=False)
        self.dream_node = ShadowDreamVerifierNode()
        self.fabric = DualSocketWhiteMatterFabric(
            host=self.cfg.ch0_host_hr,
            ch1_host=self.cfg.ch1_host_hr,
            ch1_cap_mb_s=self.cfg.qos_spec().channel1_dma_cap_mb_s,
            min_dwell_ticks=self.cfg.qos_spec().min_thalamic_dwell_ticks,
        )
        self.port0: int = 0
        self.port1: int = 0
        self._stop_evt = threading.Event()
        self._thread_ch0: Optional[threading.Thread] = None
        self._thread_ch1: Optional[threading.Thread] = None
        self.received_ch1_blobs: List[bytes] = []
        self.ticks_served: int = 0
        self.fano_syncs_served: int = 0
        self.last_fano_frame: Optional[Tensor] = None
        self._latest_hr_16 = torch.zeros((16,), dtype=torch.float32)
        self._latest_hr_16[0] = 0.70710678

    def start_background(self) -> Tuple[int, int]:
        self.port0, self.port1 = self.fabric.listen_ephemeral()
        self._stop_evt.clear()
        self._thread_ch0 = threading.Thread(target=self._accept_and_serve, daemon=True)
        self._thread_ch0.start()
        return self.port0, self.port1

    def _accept_and_serve(self) -> None:
        try:
            self.fabric.accept_pair()
        except OSError:
            return
        self._thread_ch1 = threading.Thread(target=self._serve_ch1_loop, daemon=True)
        self._thread_ch1.start()
        while not self._stop_evt.is_set():
            try:
                payload = self.fabric.recv_wave_ch0()
            except (ConnectionError, OSError, ValueError):
                break
            if len(payload) < 4:
                continue
            cmd = _CMD_HDR.unpack_from(payload, 0)[0]
            if cmd == _CMD_PING:
                self.fabric.send_wave_ch0(_CMD_HDR.pack(_CMD_PING))
            elif cmd == _CMD_FANO_SYNC:
                pkt = payload[4:]
                frame, tick = self.fano_sync.unpack_seed_packet(pkt)
                self.last_fano_frame = frame
                u_p = frame[0] + 0.5 * frame[2] - 0.3 * frame[5]
                v_p = 0.4 * frame[1] + frame[3] + 0.7 * frame[6]
                chk = self.fano_sync.verify_killing_metric(u_p, v_p, frame_7x8=frame)
                self.fano_syncs_served += 1
                self.fabric.send_wave_ch0(
                    _FANO_ACK.pack(
                        _CMD_FANO_SYNC,
                        int(tick) & 0xFFFFFFFF,
                        float(chk["ortho_err"]),
                        float(chk["lagrange_err"]),
                    )
                )
            elif cmd == _CMD_STEP_CHORD:
                vals = _CHORD_REQ.unpack(payload)
                tick = int(vals[1])
                hl_16 = torch.tensor(vals[2:18], dtype=torch.float32)
                # Reply immediately on Ch0 with H_R's latest chord/snapshot (zero compute stall on wire RTT),
                # then advance H_R's pool slice for the next tick.
                hr_16 = self._latest_hr_16
                sigma, _, _ = bilateral_16d_syndrome(hl_16, hr_16)
                ch_vec = 0.5 * (hl_16[:4] + hr_16[:4])
                cn = float(ch_vec.norm().item())
                cu = tuple(float(x / cn) for x in ch_vec.tolist()) if cn > 1e-8 else (1.0, 0.0, 0.0, 0.0)
                snap = self.seqlock.publish(
                    su2_chord=cu,
                    sigma_bilat=sigma,
                    orthant_mask=0x00FF,
                    helmholtz_consonance=0.9,
                    helmholtz_dissonance=0.1,
                    motivator_urgency=0.1,
                    tick=tick,
                )
                self.ticks_served += 1
                self.fabric.send_wave_ch0(_pack_chord_response(hr_16, snap))
                active = torch.arange(min(16, self.pool.n_motes), dtype=torch.int32, device=self.device)
                hr_step = self.pool.step_sparse(active, steps=1, use_cuda_kernel=False)
                self._latest_hr_16 = chebyshev_harmonic_chord_16d(hr_step.l5_out).mean(dim=0).cpu()
            elif cmd == _CMD_SHUTDOWN:
                self.fabric.send_wave_ch0(_CMD_HDR.pack(_CMD_SHUTDOWN))
                break

    def _serve_ch1_loop(self) -> None:
        while not self._stop_evt.is_set():
            try:
                blob = self.fabric.recv_dma_ch1()
                self.received_ch1_blobs.append(blob)
            except (ConnectionError, OSError, ValueError):
                break

    def stop(self) -> None:
        self._stop_evt.set()
        self.fabric.close()
        if self._thread_ch0 is not None and self._thread_ch0.is_alive():
            self._thread_ch0.join(timeout=1.0)
        if self._thread_ch1 is not None and self._thread_ch1.is_alive():
            self._thread_ch1.join(timeout=1.0)
        self._thread_ch0 = None
        self._thread_ch1 = None


@dataclass
class ClusterTickSummary:
    tick: int
    report: ToriAwakeTickReport
    remote_used: bool
    fallback_active: bool
    ch0_rtt_ms: float
    remote_sigma_bilat: float
    remote_snapshot_valid: bool
    questions: List[EpistemicQuestion] = field(default_factory=list)


class Phase1BilateralClusterRunner:
    """PC #1 executive runner orchestrating H_L (ToriMind) <-> H_R over dual sockets w/ fallback."""

    def __init__(
        self,
        tori: ToriMind,
        cfg: Optional[Phase1ClusterConfig] = None,
    ) -> None:
        self.tori = tori
        self.cfg = cfg or Phase1ClusterConfig()
        qos = self.cfg.qos_spec()
        self.fabric = DualSocketWhiteMatterFabric(
            host=self.cfg.ch0_host_hr,
            ch1_host=self.cfg.ch1_host_hr,
            ch1_cap_mb_s=qos.channel1_dma_cap_mb_s,
            min_dwell_ticks=qos.min_thalamic_dwell_ticks,
        )
        self.fallback_single_pc: bool = True
        self.connected: bool = False
        self.startup_questions: List[EpistemicQuestion] = []
        self.ch0_rtts_ms: List[float] = []
        self.torn_reads: int = 0
        self.simd_isa: str = detect_host_simd_isa()

    def connect_or_fallback(self, port0: Optional[int] = None, port1: Optional[int] = None) -> bool:
        """Connect to H_R companion over Wire A/B or gracefully fall back to single-PC mode."""
        p0 = self.cfg.ch0_port if port0 is None else int(port0)
        p1 = self.cfg.ch1_port if port1 is None else int(port1)
        try:
            self.fabric.connect_pair(p0, p1, timeout=self.cfg.connect_timeout_s)
            self.connected = True
            self.fallback_single_pc = False
            return True
        except OSError:
            self.connected = False
            self.fallback_single_pc = True
            self.startup_questions.append(
                EpistemicQuestion(
                    why_syndrome="companion_node_fallback",
                    what_anchor="ch0_wire_a",
                    where_area=0,
                    sigma_bilat=1.0,
                    tick=self.tori.tick,
                )
            )
            return False

    def sync_fano_frame(self) -> Dict[str, object]:
        """Transmit 96 B 3->7 Fano callosal frame seed packet over Ch0 and verify H_R ack."""
        if not self.connected or self.fallback_single_pc:
            return {"synced": False, "fallback_single_pc": True}
        eye8 = torch.eye(8, dtype=torch.float64)
        pkt = FanoCallosalFrameSync.pack_seed_packet(eye8[1], eye8[2], eye8[4], tick=self.tori.tick)
        t0 = time.perf_counter()
        q = self.fabric.send_wave_ch0(_CMD_HDR.pack(_CMD_FANO_SYNC) + pkt)
        if q is not None:
            self.fallback_single_pc = True
            self.connected = False
            return {"synced": False, "question": q}
        ack = self.fabric.recv_wave_ch0()
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        cmd, rx_tick, ortho_err, lag_err = _FANO_ACK.unpack(ack)
        return {
            "synced": cmd == _CMD_FANO_SYNC,
            "packet_bytes": len(pkt),
            "rx_tick": int(rx_tick),
            "ortho_err": float(ortho_err),
            "lagrange_err": float(lag_err),
            "ch0_rtt_ms": float(rtt_ms),
        }

    def step_cluster_tick(self, **awake_kwargs: object) -> ClusterTickSummary:
        """Advance ToriMind (H_L) and exchange 16D harmonic chords with H_R over Channel 0."""
        rep = self.tori.step_awake_tick(**awake_kwargs)  # type: ignore[arg-type]
        questions = list(rep.questions)
        if not self.connected or self.fallback_single_pc:
            return ClusterTickSummary(
                tick=rep.tick,
                report=rep,
                remote_used=False,
                fallback_active=True,
                ch0_rtt_ms=0.0,
                remote_sigma_bilat=rep.bilateral.sigma_bilat,
                remote_snapshot_valid=True,
                questions=questions,
            )

        # Build 16D harmonic chord from H_L snapshot
        hl_q = torch.tensor(rep.bilateral.snapshot.su2_chord, dtype=torch.float32).unsqueeze(0)
        hl_16 = chebyshev_harmonic_chord_16d(hl_q).reshape(16).tolist()
        req = _CHORD_REQ.pack(_CMD_STEP_CHORD, int(rep.tick) & 0xFFFFFFFF, *[float(x) for x in hl_16])

        t0 = time.perf_counter()
        q_err = self.fabric.send_wave_ch0(req)
        if q_err is not None:
            self.connected = False
            self.fallback_single_pc = True
            questions.append(q_err)
            return ClusterTickSummary(
                tick=rep.tick,
                report=rep,
                remote_used=False,
                fallback_active=True,
                ch0_rtt_ms=0.0,
                remote_sigma_bilat=rep.bilateral.sigma_bilat,
                remote_snapshot_valid=True,
                questions=questions,
            )
        try:
            resp = self.fabric.recv_wave_ch0()
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            _, snap = _unpack_chord_response(resp)
            valid = snap.is_valid()
            if not valid:
                self.torn_reads += 1
            self.ch0_rtts_ms.append(rtt_ms)
            return ClusterTickSummary(
                tick=rep.tick,
                report=rep,
                remote_used=True,
                fallback_active=False,
                ch0_rtt_ms=float(rtt_ms),
                remote_sigma_bilat=float(snap.sigma_bilat),
                remote_snapshot_valid=valid,
                questions=questions,
            )
        except (ConnectionError, OSError, ValueError):
            self.connected = False
            self.fallback_single_pc = True
            q_drop = EpistemicQuestion(
                why_syndrome="remote_lobe_offline",
                what_anchor="ch0_wave_bus",
                where_area=0,
                sigma_bilat=1.0,
                tick=rep.tick,
            )
            questions.append(q_drop)
            return ClusterTickSummary(
                tick=rep.tick,
                report=rep,
                remote_used=False,
                fallback_active=True,
                ch0_rtt_ms=0.0,
                remote_sigma_bilat=rep.bilateral.sigma_bilat,
                remote_snapshot_valid=False,
                questions=questions,
            )

    def replicate_quiescent_slab_ch1(self, slab_bytes: bytes, *, col_id: int = 0) -> Optional[EpistemicQuestion]:
        if not self.connected or self.fallback_single_pc:
            return EpistemicQuestion("remote_lobe_offline", "ch1_dma_bus", 0, 1.0, self.tori.tick)
        return self.fabric.send_dma_ch1(slab_bytes, col_id=col_id, tick=self.tori.tick)

    def close(self) -> None:
        if self.connected:
            try:
                self.fabric.send_wave_ch0(_CMD_HDR.pack(_CMD_SHUTDOWN))
            except OSError:
                pass
        self.connected = False
        self.fabric.close()
