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

import math
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mote.bilateral import bilateral_16d_syndrome, chebyshev_harmonic_chord_16d, su2_orthant_bitmask
from mote.callosum import (
    CallosumSeqLock,
    CallosumSnapshot,
    EpistemicQuestion,
    FanoCallosalFrameSync,
    claustrum_gnw_s4_cubature_consolidate,
    pack_sparse_maybe_spinors,
    unpack_sparse_maybe_spinors,
)
from mote.column_engine import SparseMoteColumnPool
from mote.column_spec import (
    HUMAN_CEREBELLUM_NEURONS,
    HUMAN_WHOLE_BRAIN_86_11B_NEURONS,
    HUMAN_WHOLE_BRAIN_NEURONS,
    PHASE1_TARGET_BRAIN_NEURONS,
    TILE_FORMAT_V2_FULL_NF4_86B,
    TILE_FORMAT_V2_POST_FP32,
    TILE_FORMAT_V3_GENOMIC_TERNARY,
    auto_select_whole_brain_tile_mode,
)
from mote.connectome_64 import CANONICAL_64_AREAS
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
        device: Optional[str] = None,
        persistent_daemon: bool = False,
        tile_format: Optional[str] = None,
    ) -> None:
        self.cfg = cfg or Phase1ClusterConfig.for_loopback_test()
        self.d_right: float = 0.0
        self.simd_isa: str = detect_host_simd_isa()
        dev_str = ("cuda:0" if torch.cuda.is_available() else "cpu") if device is None else str(device)
        self.device = torch.device(dev_str)
        self.use_cuda_kernel = (self.device.type == "cuda") and torch.cuda.is_available()
        self.persistent_daemon = bool(persistent_daemon)
        self.pool = SparseMoteColumnPool(
            n_motes=pool_capacity_motes, device=self.device, tile_format=tile_format
        )
        # Vectorized right-hemisphere-biased canonical area init (< 0.2 ms even at 2.62M motes!)
        r_areas = [a for a in CANONICAL_64_AREAS if a.lateralization in ("R", "B")]
        idx = torch.arange(self.pool.n_motes, device=self.device) % len(r_areas)
        area_lut = torch.tensor([a.area_idx for a in r_areas], dtype=torch.int32, device=self.device)
        arch_lut = torch.tensor([a.archetype for a in r_areas], dtype=torch.uint8, device=self.device)
        self.pool.col_area_ids.copy_(area_lut[idx])
        self.pool.col_archetypes.copy_(arch_lut[idx])
        self._hr_active_count = min(len(r_areas), self.pool.n_motes)
        self._hr_active_ids = torch.arange(self._hr_active_count, dtype=torch.int32, device=self.device)
        for cid in range(self._hr_active_count):
            self.pool.acquire_awake_slot(cid)
        from mote.connectome_64 import WhiteMatterConnectome64

        self.connectome = WhiteMatterConnectome64(self.pool.control_plane.white_matter_raw)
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
        self.received_ch1_blobs: Deque[bytes] = deque(maxlen=512)
        self.installed_ch1_columns: Dict[int, int] = {}
        self.ticks_served: int = 0
        self.fano_syncs_served: int = 0
        self.sessions_served: int = 0
        self.last_fano_frame: Optional[Tensor] = None
        self._latest_hr_16 = chebyshev_harmonic_chord_16d(
            torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
        )[0]
        self._latest_orthant_mask: int = su2_orthant_bitmask(self.pool.psi_pool[: min(16, self.pool.n_motes), :16])
        self._hr_state_lock = threading.Lock()

    def start_background(self) -> Tuple[int, int]:
        # Bind configured production ports (29500/29501) or ephemeral (0/0) for loopback tests
        self.port0, self.port1 = self.fabric.listen(self.cfg.ch0_port, self.cfg.ch1_port)
        self._stop_evt.clear()
        self._thread_ch0 = threading.Thread(target=self._accept_and_serve, daemon=True)
        self._thread_ch0.start()
        return self.port0, self.port1

    def _install_ch1_column_blob(self, col_id: int, tick: int, blob: bytes) -> None:
        """Install an incoming Ch-1 sparse spinor or raw quiescent Mote row into H_R state."""
        target_cid = (int(col_id) % self.pool.n_motes) if int(col_id) >= 0 else 0
        installed = False
        if len(blob) >= 12 and blob[:4] in (b"MSPB", b"MSPF"):
            sp = unpack_sparse_maybe_spinors(blob, device=str(self.device))
            if sp.ndim == 2 and sp.shape[1] == 4 and sp.shape[0] > 0:
                n_rows = min(256, int(sp.shape[0]))
                with self._hr_state_lock:
                    self.pool.psi_pool[target_cid, :n_rows].copy_(
                        sp[:n_rows].to(device=self.device, dtype=self.pool.psi_pool.dtype)
                    )
                    self.pool.acquire_awake_slot(target_cid)
                    if (
                        int(self._hr_active_ids.numel()) < self.pool.k_active_max
                        and not bool((self._hr_active_ids == target_cid).any().item())
                    ):
                        self._hr_active_ids = torch.cat(
                            [
                                self._hr_active_ids,
                                torch.tensor([target_cid], dtype=torch.int32, device=self.device),
                            ],
                            dim=0,
                        )
                        self._hr_active_count = int(self._hr_active_ids.numel())
                installed = True
        elif len(blob) == 768:
            from mote.slab_pager import unpack_mote_batch_from_768b_v3

            unpacked = unpack_mote_batch_from_768b_v3(
                torch.frombuffer(bytearray(blob), dtype=torch.uint8).view(1, 768)
            )
            taps_key = "nf4_domega_u32" if "nf4_domega_u32" in unpacked else "nf4_taps_u32"
            with self._hr_state_lock:
                self.pool.psi_pool[target_cid].copy_(
                    unpacked["psi"][0].to(device=self.device, dtype=self.pool.psi_pool.dtype)
                )
                self.pool.nf4_taps_u32[target_cid].copy_(unpacked[taps_key][0].to(device=self.device))
                self.pool.scales_fp16[target_cid].copy_(unpacked["scales_fp16"][0].to(device=self.device))
                self.pool.w_out_scale_fp16[target_cid] = unpacked["w_out_scale_fp16"][0].to(device=self.device)
                self.pool.acquire_awake_slot(target_cid)
            installed = True
        elif len(blob) == 1536:
            from mote.slab_pager import unpack_mote_batch_from_1536b_v2

            unpacked = unpack_mote_batch_from_1536b_v2(
                torch.frombuffer(bytearray(blob), dtype=torch.uint8).view(1, 1536)
            )
            taps_key = "nf4_domega_u32" if "nf4_domega_u32" in unpacked else "nf4_taps_u32"
            with self._hr_state_lock:
                self.pool.psi_pool[target_cid].copy_(
                    unpacked["psi"][0].to(device=self.device, dtype=self.pool.psi_pool.dtype)
                )
                self.pool.nf4_taps_u32[target_cid].copy_(unpacked[taps_key][0].to(device=self.device))
                self.pool.scales_fp16[target_cid].copy_(unpacked["scales_fp16"][0].to(device=self.device))
                self.pool.w_out_scale_fp16[target_cid] = unpacked["w_out_scale_fp16"][0].to(device=self.device)
                self.pool.acquire_awake_slot(target_cid)
            installed = True
        if installed:
            with self._hr_state_lock:
                self.installed_ch1_columns[int(col_id)] = int(tick)

    def _accept_and_serve(self) -> None:
        while not self._stop_evt.is_set():
            try:
                self.fabric.accept_pair()
            except OSError:
                if self._stop_evt.is_set():
                    break
                continue
            self.sessions_served += 1
            session_stop = threading.Event()

            def _ch1_loop() -> None:
                while not self._stop_evt.is_set() and not session_stop.is_set():
                    try:
                        col_id, rx_tick, _msg_id, blob = self.fabric.recv_dma_ch1_with_meta()
                        self.received_ch1_blobs.append(blob)
                        self._install_ch1_column_blob(col_id, rx_tick, blob)
                    except (ConnectionError, OSError, ValueError):
                        break

            self._thread_ch1 = threading.Thread(target=_ch1_loop, daemon=True)
            self._thread_ch1.start()
            explicit_shutdown = False
            try:
                while not self._stop_evt.is_set():
                    try:
                        payload = self.fabric.recv_wave_ch0()
                    except (ConnectionError, OSError, ValueError, struct.error):
                        break
                    if len(payload) < 4:
                        continue
                    cmd = _CMD_HDR.unpack_from(payload, 0)[0]
                    if cmd == _CMD_PING:
                        self.fabric.send_wave_ch0(_CMD_HDR.pack(_CMD_PING))
                    elif cmd == _CMD_FANO_SYNC:
                        pkt = payload[4:]
                        try:
                            frame, tick = self.fano_sync.unpack_seed_packet(pkt)
                        except (ValueError, struct.error):
                            continue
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
                        if len(payload) != _CHORD_REQ.size:
                            continue
                        vals = _CHORD_REQ.unpack(payload)
                        tick = int(vals[1])
                        hl_16 = torch.tensor(vals[2:18], dtype=torch.float32)
                        with self._hr_state_lock:
                            hr_16 = self._latest_hr_16.clone()
                            orthant_mask = self._latest_orthant_mask
                        sigma, _, _ = bilateral_16d_syndrome(hl_16, hr_16)
                        cos_lr = float((hl_16 * hr_16).sum().item()) / max(
                            1e-8, float(hl_16.norm().item() * hr_16.norm().item())
                        )
                        if not math.isfinite(cos_lr):
                            cos_lr = 0.0
                        if not math.isfinite(sigma):
                            sigma = 0.0
                        e_cons = 0.5 * (1.0 + max(-1.0, min(1.0, cos_lr)))
                        e_diss = 1.0 - e_cons
                        ch_vec = 0.5 * (hl_16[:4] + hr_16[:4])
                        cn = float(ch_vec.norm().item())
                        cu = tuple(float(x / cn) for x in ch_vec.tolist()) if (math.isfinite(cn) and cn > 1e-8) else (1.0, 0.0, 0.0, 0.0)
                        snap = self.seqlock.publish(
                            su2_chord=cu,
                            sigma_bilat=sigma,
                            orthant_mask=orthant_mask,
                            helmholtz_consonance=e_cons,
                            helmholtz_dissonance=e_diss,
                            motivator_urgency=min(1.0, sigma),
                            tick=tick,
                        )
                        self.ticks_served += 1
                        self.fabric.send_wave_ch0(_pack_chord_response(hr_16, snap))
                        # Feed incoming H_L callosal chord into Claustrum (43) FF (L4) & FB (L5 apical BAC)
                        hl_4x4 = hl_16.view(4, 4).to(self.device)
                        self.pool.control_plane.areal_cavities[0, 43, :64].copy_(hl_4x4.repeat(16, 1))
                        self.pool.control_plane.areal_cavities[1, 43, :32].copy_(hl_4x4.repeat(8, 1))
                        active = self._hr_active_ids
                        hr_step = self.pool.step_sparse(
                            active,
                            areal_ff=self.pool.control_plane.areal_cavities[0],
                            areal_fb=self.pool.control_plane.areal_cavities[1],
                            steps=4,
                            d_base=0.5 + self.d_right,
                            use_cuda_kernel=self.use_cuda_kernel,
                            validate_ids=False,
                            clone_outputs=False,
                        )
                        # Propagate Claustrum (43) activity across H_R's 64-area connectome delay ring
                        # normalized by per-area active column count (matches ToriMind.step_awake_tick).
                        l23_64 = torch.zeros((64, 4), dtype=torch.float32, device=self.device)
                        l5_64 = torch.zeros((64, 4), dtype=torch.float32, device=self.device)
                        act_areas = self.pool.col_area_ids[active.long()].long().clamp(0, 63)
                        l23_64.index_add_(0, act_areas, hr_step.l23_err.to(self.device))
                        l5_64.index_add_(0, act_areas, hr_step.l5_out.to(self.device))
                        counts = torch.zeros((64, 1), dtype=torch.float32, device=self.device)
                        counts.index_add_(0, act_areas, torch.ones((act_areas.shape[0], 1), dtype=torch.float32, device=self.device))
                        inv_c = torch.where(counts > 0, 1.0 / counts.clamp_min(1.0), torch.zeros_like(counts))
                        l23_64 = l23_64 * inv_c
                        l5_64 = l5_64 * inv_c
                        self.connectome.step_delay_ring(
                            l23_64,
                            l5_64,
                            areal_cavities=self.pool.control_plane.areal_cavities,
                            cavity_mix=0.25,
                        )
                        hr_l5_cpu = hr_step.l5_out.detach().cpu()
                        new_hr_16 = chebyshev_harmonic_chord_16d(hr_l5_cpu).mean(dim=0)
                        new_orthant = su2_orthant_bitmask(hr_l5_cpu)
                        with self._hr_state_lock:
                            self._latest_hr_16 = new_hr_16
                            self._latest_orthant_mask = new_orthant
                    elif cmd == _CMD_SHUTDOWN:
                        self.fabric.send_wave_ch0(_CMD_HDR.pack(_CMD_SHUTDOWN))
                        explicit_shutdown = True
                        break
            finally:
                session_stop.set()
                self.fabric._drop_ch0()
                self.fabric._drop_ch1()
                if self._thread_ch1 is not None and self._thread_ch1.is_alive():
                    self._thread_ch1.join(timeout=1.0)
                self._thread_ch1 = None
            if explicit_shutdown and not self.persistent_daemon:
                break

    def decode_last_ch1_sparse_spinors(self, *, device: str = "cpu") -> Optional[Tensor]:
        """Decode the most recently received zero-bias `[Maybe Spinor]` sparse `Ch1` packet."""
        for blob in reversed(tuple(self.received_ch1_blobs)):
            if len(blob) >= 12 and blob[:4] in (b"MSPB", b"MSPF"):
                return unpack_sparse_maybe_spinors(blob, device=device)
        return None

    def consolidate_claustrum_gnw_s4(
        self,
        psi_left_4: Tensor,
        *,
        u_ball_3: Optional[Tensor] = None,
        loop_phase_t: float = 1.0,
        link_u_lr_4: Optional[Tensor] = None,
    ) -> Dict[str, object]:
        """Consolidate `H_L` chord with `H_R`'s live `Claustrum_GNW` (`area_id=43`) state on `S^4`."""
        with self._hr_state_lock:
            hr_4 = self._latest_hr_16[:4].to(device=psi_left_4.device, dtype=psi_left_4.dtype).clone()
        if psi_left_4.dim() > 1:
            hr_4 = hr_4.unsqueeze(0).expand_as(psi_left_4)
        return claustrum_gnw_s4_cubature_consolidate(
            psi_left_4, hr_4, u_ball_3=u_ball_3, loop_phase_t=loop_phase_t, link_u_lr_4=link_u_lr_4
        )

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
        self.ch0_rtts_ms: Deque[float] = deque(maxlen=4096)
        self.torn_reads: int = 0
        self.simd_isa: str = detect_host_simd_isa()
        self.last_remote_hr_16: Optional[Tensor] = None
        self._auto_reconnect_enabled: bool = False
        self._last_port0: int = 0
        self._last_port1: int = 0

    def connect_or_fallback(self, port0: Optional[int] = None, port1: Optional[int] = None) -> bool:
        """Connect over Wire A (ch0_host_hr), falling back to Wire B (ch1_host_hr) then single-PC."""
        p0 = self.cfg.ch0_port if port0 is None else int(port0)
        p1 = self.cfg.ch1_port if port1 is None else int(port1)
        self._last_port0 = int(p0)
        self._last_port1 = int(p1)
        self._auto_reconnect_enabled = (self._last_port0 > 0 and self._last_port1 > 0)
        candidates = [(self.cfg.ch0_host_hr, self.cfg.ch1_host_hr)]
        if self.cfg.ch1_host_hr != self.cfg.ch0_host_hr:
            candidates.append((self.cfg.ch1_host_hr, self.cfg.ch1_host_hr))

        for h0, h1 in candidates:
            try:
                self.fabric.host = h0
                self.fabric.ch1_host = h1
                self.fabric.connect_pair(
                    p0,
                    p1,
                    timeout=self.cfg.connect_timeout_s,
                    ch0_io_timeout=0.018,
                )
                self.connected = True
                self.fallback_single_pc = False
                return True
            except OSError:
                continue

        self.connected = False
        self.fallback_single_pc = True
        self.startup_questions.append(
            EpistemicQuestion(
                why_syndrome="companion_node_fallback",
                what_anchor="ch0_wire_a",
                where_area=43,  # canonical Claustrum_GNW
                sigma_bilat=1.0,
                tick=self.tori.tick,
            )
        )
        return False

    def _try_fast_reconnect(self) -> bool:
        """Bounded non-stalling auto-reconnect & Fano resync after H_R restart."""
        if not self._auto_reconnect_enabled or self._last_port0 <= 0 or self._last_port1 <= 0:
            return False
        self.fabric._drop_ch0()
        self.fabric._drop_ch1()
        candidates = [(self.cfg.ch0_host_hr, self.cfg.ch1_host_hr)]
        if self.cfg.ch1_host_hr != self.cfg.ch0_host_hr:
            candidates.append((self.cfg.ch1_host_hr, self.cfg.ch1_host_hr))
        for h0, h1 in candidates:
            try:
                self.fabric.host = h0
                self.fabric.ch1_host = h1
                self.fabric.connect_pair(
                    self._last_port0,
                    self._last_port1,
                    timeout=0.008,
                    ch0_io_timeout=0.018,
                )
                self.connected = True
                self.fallback_single_pc = False
                fano = self.sync_fano_frame()
                if bool(fano.get("synced")):
                    return True
                self.fabric._drop_ch0()
                self.fabric._drop_ch1()
            except OSError:
                self.fabric._drop_ch0()
                self.fabric._drop_ch1()
                continue
        self.connected = False
        self.fallback_single_pc = True
        return False

    def sync_fano_frame(self) -> Dict[str, object]:
        """Transmit 96 B 3->7 Fano callosal frame seed packet over Ch0 and verify H_R ack."""
        if not self.connected or self.fallback_single_pc:
            return {"synced": False, "fallback_single_pc": True}
        eye8 = torch.eye(8, dtype=torch.float64)
        expected_tick = int(self.tori.tick) & 0xFFFFFFFF
        pkt = FanoCallosalFrameSync.pack_seed_packet(eye8[1], eye8[2], eye8[4], tick=expected_tick)
        t0 = time.perf_counter()
        q = self.fabric.send_wave_ch0(_CMD_HDR.pack(_CMD_FANO_SYNC) + pkt)
        if q is not None:
            self.fallback_single_pc = True
            self.connected = False
            return {"synced": False, "question": q}
        try:
            ack = self.fabric.recv_wave_ch0()
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            cmd, rx_tick, ortho_err, lag_err = _FANO_ACK.unpack(ack)
        except (ConnectionError, OSError, ValueError, struct.error):
            self.fallback_single_pc = True
            self.connected = False
            return {
                "synced": False,
                "question": EpistemicQuestion("remote_lobe_offline", "fano_sync_ack", 43, 1.0, self.tori.tick),
            }
        err_ok = (
            math.isfinite(float(ortho_err))
            and math.isfinite(float(lag_err))
            and max(abs(float(ortho_err)), abs(float(lag_err))) <= 1e-3
        )
        synced = (cmd == _CMD_FANO_SYNC) and ((int(rx_tick) & 0xFFFFFFFF) == expected_tick) and err_ok
        return {
            "synced": bool(synced),
            "packet_bytes": len(pkt),
            "rx_tick": int(rx_tick),
            "ortho_err": float(ortho_err),
            "lagrange_err": float(lag_err),
            "ch0_rtt_ms": float(rtt_ms),
        }

    def step_cluster_tick(self, **awake_kwargs: object) -> ClusterTickSummary:
        """Advance ToriMind (H_L) fed with the REAL PC #2 H_R 16D chord over Channel 0."""
        if (not self.connected or self.fallback_single_pc) and self._auto_reconnect_enabled:
            self._try_fast_reconnect()
        kw = dict(awake_kwargs)
        if self.connected and not self.fallback_single_pc and self.last_remote_hr_16 is not None:
            kw.setdefault("external_hr_chord_16", self.last_remote_hr_16)
        rep = self.tori.step_awake_tick(**kw)  # type: ignore[arg-type]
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

        # Build 16D harmonic chord from pure H_L output (never blended 0.5*(H_L+H_R) echo!).
        if rep.bilateral.chord_left_16 is not None:
            hl_16 = rep.bilateral.chord_left_16.detach().float().cpu().reshape(16).tolist()
        else:
            hl_q = torch.tensor(rep.bilateral.snapshot.su2_chord, dtype=torch.float32).unsqueeze(0)
            hl_16 = chebyshev_harmonic_chord_16d(hl_q).reshape(16).tolist()
        req = _CHORD_REQ.pack(_CMD_STEP_CHORD, int(rep.tick) & 0xFFFFFFFF, *[float(x) for x in hl_16])

        t0 = time.perf_counter()
        q_err = self.fabric.send_wave_ch0(req)
        if q_err is not None:
            self.connected = False
            self.fallback_single_pc = True
            self.last_remote_hr_16 = None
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
            hr_16, snap = _unpack_chord_response(resp)
            hr_finite = bool(torch.isfinite(hr_16).all().item())
            snap_finite = (
                math.isfinite(float(snap.sigma_bilat))
                and math.isfinite(float(snap.helmholtz_consonance))
                and math.isfinite(float(snap.helmholtz_dissonance))
                and math.isfinite(float(snap.motivator_urgency))
                and all(math.isfinite(float(v)) for v in snap.su2_chord)
            )
            tick_ok = (int(snap.tick) & 0xFFFFFFFF) == (int(rep.tick) & 0xFFFFFFFF)
            valid = bool(snap.is_valid() and hr_finite and snap_finite and tick_ok)
            if not valid:
                self.torn_reads += 1
            else:
                # Retain real remote H_R chord so ToriMind & Observatory never run a fake local split!
                self.last_remote_hr_16 = hr_16.clone()
            self.ch0_rtts_ms.append(rtt_ms)
            return ClusterTickSummary(
                tick=rep.tick,
                report=rep,
                remote_used=True,
                fallback_active=False,
                ch0_rtt_ms=float(rtt_ms),
                remote_sigma_bilat=float(snap.sigma_bilat) if snap_finite else 0.0,
                remote_snapshot_valid=valid,
                questions=questions,
            )
        except (ConnectionError, OSError, ValueError, struct.error):
            self.connected = False
            self.fallback_single_pc = True
            self.last_remote_hr_16 = None
            q_drop = EpistemicQuestion(
                why_syndrome="remote_lobe_offline",
                what_anchor="ch0_wave_bus",
                where_area=43,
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

    def replicate_sparse_spinors_ch1(
        self,
        spinors_nx4: Tensor,
        *,
        col_id: int = 0,
        active_eps: float = 1e-7,
        use_bf16: bool = True,
    ) -> Tuple[Optional[EpistemicQuestion], int]:
        """Compact & send a zero-bias `[Maybe Spinor]` packet over `Ch1` (`4x-12x` smaller)."""
        pkt = pack_sparse_maybe_spinors(spinors_nx4, active_eps=active_eps, use_bf16=use_bf16)
        q = self.replicate_quiescent_slab_ch1(pkt, col_id=col_id)
        return q, len(pkt)

    def consolidate_claustrum_gnw_s4(
        self,
        psi_left_4: Tensor,
        *,
        psi_right_4: Optional[Tensor] = None,
        u_ball_3: Optional[Tensor] = None,
        loop_phase_t: float = 1.0,
        link_u_lr_4: Optional[Tensor] = None,
    ) -> Dict[str, object]:
        """Run bilateral `S^4` + `MinCyc S^4` + 84-node `Delta_5` `Claustrum_GNW` consolidation."""
        if psi_right_4 is None:
            if self.last_remote_hr_16 is not None:
                pr = self.last_remote_hr_16[:4].to(device=psi_left_4.device, dtype=psi_left_4.dtype)
                if psi_left_4.dim() > 1:
                    pr = pr.unsqueeze(0).expand_as(psi_left_4)
            else:
                pr = psi_left_4
        else:
            pr = psi_right_4
        return claustrum_gnw_s4_cubature_consolidate(
            psi_left_4, pr, u_ball_3=u_ball_3, loop_phase_t=loop_phase_t, link_u_lr_4=link_u_lr_4
        )

    def close(self) -> None:
        if self.connected:
            try:
                self.fabric.send_wave_ch0(_CMD_HDR.pack(_CMD_SHUTDOWN))
            except OSError:
                pass
        self.connected = False
        self.fabric.close()


_BYTES_PER_GIB = 1024 ** 3


@dataclass(frozen=True)
class DualPCRamConfig:
    """2-PC VRAM + Warm RAM sizing verifier for post-FP32 v2 tiles & 4-claw cerebellum.

    - Existing 2 PCs (`2 x RTX 3090`, `40 GiB` hot VRAM + `81 GiB` warm RAM):
      fits >= `17.08B` live (`17.18B` exact, `0` NVMe paging).
    - Upgraded 2 PCs (`4 x RTX 3090`, `80 GiB` hot VRAM + `216 GiB` warm RAM):
      fits >= `86.06B` whole human brain live (`5.37B` hot + `11.67B` warm + `69.03B` 4-claw cerebellum).
    """

    label: str
    gpu_count: int
    usable_hot_vram_gib: float
    usable_warm_ram_gib: float
    tile_format: str = TILE_FORMAT_V2_POST_FP32
    active_bytes_per_neuron: int = 16
    warm_bytes_per_neuron: int = 6
    cerebellar_bytes_per_cell: float = 2.0
    warm_cortical_subcortical_neurons: int = 0
    cerebellar_cells: int = 50_000_000

    @classmethod
    def for_existing_2pc(cls) -> "DualPCRamConfig":
        return cls(
            label="existing_2pc_2x3090",
            gpu_count=2,
            usable_hot_vram_gib=40.0,
            usable_warm_ram_gib=81.0,
            tile_format=TILE_FORMAT_V2_POST_FP32,
            active_bytes_per_neuron=16,
            warm_bytes_per_neuron=6,
            cerebellar_bytes_per_cell=2.0,
            warm_cortical_subcortical_neurons=0,
            cerebellar_cells=50_000_000,
        )

    @classmethod
    def for_upgraded_2pc_whole_brain(cls) -> "DualPCRamConfig":
        return cls(
            label="upgraded_2pc_4x3090",
            gpu_count=4,
            usable_hot_vram_gib=80.0,
            usable_warm_ram_gib=216.0,
            tile_format=TILE_FORMAT_V2_POST_FP32,
            active_bytes_per_neuron=16,
            warm_bytes_per_neuron=6,
            cerebellar_bytes_per_cell=2.0,
            warm_cortical_subcortical_neurons=11_667_000_000,
            cerebellar_cells=HUMAN_CEREBELLUM_NEURONS,
        )

    @classmethod
    def for_current_2pc_128gib_genomic_86b(cls) -> "DualPCRamConfig":
        """Current 2 PCs (2x64 GiB DDR + 2x RTX 3090 = 41 GiB VRAM) running full 86.11B in 88.25 GiB."""
        return cls(
            label="current_2pc_128gib_genomic_ternary_86b",
            gpu_count=2,
            usable_hot_vram_gib=41.0,
            usable_warm_ram_gib=109.0,
            tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY,
            active_bytes_per_neuron=16,
            warm_bytes_per_neuron=3,
            cerebellar_bytes_per_cell=0.75,
            warm_cortical_subcortical_neurons=14_330_000_000,
            cerebellar_cells=HUMAN_CEREBELLUM_NEURONS,
        )

    @classmethod
    def for_asymmetric_192gib_full_nf4_86b(cls) -> "DualPCRamConfig":
        """Overnight 192 GiB (128+64) + 2x RTX 3090 running Full-NF4 86.11B in 128.29 GiB."""
        return cls(
            label="asymmetric_192gib_full_nf4_86b",
            gpu_count=2,
            usable_hot_vram_gib=41.0,
            usable_warm_ram_gib=173.0,
            tile_format=auto_select_whole_brain_tile_mode(173.0),
            active_bytes_per_neuron=16,
            warm_bytes_per_neuron=6,
            cerebellar_bytes_per_cell=0.75,
            warm_cortical_subcortical_neurons=14_330_000_000,
            cerebellar_cells=HUMAN_CEREBELLUM_NEURONS,
        )

    @classmethod
    def for_solo_single_pc_128gib_86b(cls, *, gpu_count: int = 1, usable_hot_vram_gib: Optional[float] = None) -> "DualPCRamConfig":
        """Solo single-PC 6upLabs PC (128 GiB DDR5 = 113 GiB usable) running 86.11B Genomic-Ternary."""
        g_cnt = int(gpu_count)
        if g_cnt < 1:
            raise ValueError(f"gpu_count must be >= 1, got {gpu_count}.")
        hot_gib = float(20.5 * g_cnt) if usable_hot_vram_gib is None else float(usable_hot_vram_gib)
        if hot_gib <= 0.0:
            raise ValueError(f"usable_hot_vram_gib must be positive, got {hot_gib}.")
        hot_b = int(hot_gib * _BYTES_PER_GIB)
        hot_n = hot_b // 16
        warm_n = max(0, (PHASE1_TARGET_BRAIN_NEURONS) - hot_n)
        return cls(
            label=f"solo_pc_128gib_{g_cnt}x3090_genomic_86b",
            gpu_count=g_cnt,
            usable_hot_vram_gib=hot_gib,
            usable_warm_ram_gib=113.0,
            tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY,
            active_bytes_per_neuron=16,
            warm_bytes_per_neuron=3,
            cerebellar_bytes_per_cell=0.75,
            warm_cortical_subcortical_neurons=warm_n,
            cerebellar_cells=HUMAN_CEREBELLUM_NEURONS,
        )

    @property
    def cerebellar_storage_bytes(self) -> int:
        if abs(self.cerebellar_bytes_per_cell - 0.75) < 1e-9:
            return (self.cerebellar_cells * 3 + 3) // 4
        return int(round(self.cerebellar_cells * self.cerebellar_bytes_per_cell))

    @property
    def hot_vram_bytes(self) -> int:
        return int(self.usable_hot_vram_gib * _BYTES_PER_GIB)

    @property
    def warm_ram_bytes(self) -> int:
        return int(self.usable_warm_ram_gib * _BYTES_PER_GIB)

    @property
    def hot_neurons(self) -> int:
        return self.hot_vram_bytes // self.active_bytes_per_neuron

    @property
    def max_warm_only_neurons(self) -> int:
        return self.warm_ram_bytes // self.warm_bytes_per_neuron

    @property
    def split_warm_bytes_required(self) -> int:
        return (
            self.warm_cortical_subcortical_neurons * self.warm_bytes_per_neuron
            + self.cerebellar_storage_bytes
        )

    @property
    def live_capacity_neurons(self) -> int:
        if self.warm_cortical_subcortical_neurons > 0:
            return self.hot_neurons + self.warm_cortical_subcortical_neurons + self.cerebellar_cells
        return self.hot_neurons + self.max_warm_only_neurons

    def sizing_report(self) -> Dict[str, object]:
        warm_used_ok = (
            self.split_warm_bytes_required <= self.warm_ram_bytes
            if self.warm_cortical_subcortical_neurons > 0
            else (self.cerebellar_storage_bytes <= self.warm_ram_bytes)
        )
        fits_phase1 = self.live_capacity_neurons >= PHASE1_TARGET_BRAIN_NEURONS and warm_used_ok
        fits_whole = self.live_capacity_neurons >= HUMAN_WHOLE_BRAIN_NEURONS and warm_used_ok
        fits_86_11b = self.live_capacity_neurons >= HUMAN_WHOLE_BRAIN_86_11B_NEURONS and warm_used_ok
        return {
            "label": self.label,
            "tile_format": self.tile_format,
            "gpu_count": self.gpu_count,
            "usable_hot_vram_gib": self.usable_hot_vram_gib,
            "usable_warm_ram_gib": self.usable_warm_ram_gib,
            "hot_neurons": self.hot_neurons,
            "warm_only_neurons": self.max_warm_only_neurons,
            "cerebellar_cells": self.cerebellar_cells,
            "cerebellar_bytes_per_cell": self.cerebellar_bytes_per_cell,
            "split_warm_bytes_required": self.split_warm_bytes_required,
            "split_warm_gib_required": self.split_warm_bytes_required / _BYTES_PER_GIB,
            "warm_budget_ok": warm_used_ok,
            "live_capacity_neurons": self.live_capacity_neurons,
            "fits_phase1_17_08b": fits_phase1,
            "fits_whole_brain_86_06b": fits_whole,
            "fits_whole_brain_86_11b": fits_86_11b,
        }


@dataclass(frozen=True)
class AsymmetricClusterShardConfig:
    """Asymmetric 2:1 RAM & PCIe-weighted shard balancer (9950X PCIe 4.0 vs 1950X PCIe 3.0)."""

    node1_label: str = "9950X_pcie4"
    node1_ram_gib: float = 128.0
    node1_pcie_gb_s: float = 27.06
    node2_label: str = "1950X_pcie3"
    node2_ram_gib: float = 64.0
    node2_pcie_gb_s: float = 12.10

    def __post_init__(self) -> None:
        if self.node1_ram_gib < 0.0 or self.node2_ram_gib < 0.0:
            raise ValueError("Node RAM capacities must be non-negative.")
        if (self.node1_ram_gib + self.node2_ram_gib) <= 0.0:
            raise ValueError("Total cluster RAM capacity must be strictly positive.")
        if self.node1_pcie_gb_s < 0.0 or self.node2_pcie_gb_s < 0.0:
            raise ValueError("Node PCIe bandwidths must be non-negative.")

    @property
    def total_ram_gib(self) -> float:
        return self.node1_ram_gib + self.node2_ram_gib

    @property
    def node1_ram_fraction(self) -> float:
        return self.node1_ram_gib / self.total_ram_gib

    @property
    def node2_ram_fraction(self) -> float:
        return self.node2_ram_gib / self.total_ram_gib

    @property
    def node1_pcie_fraction(self) -> float:
        tot = self.node1_pcie_gb_s + self.node2_pcie_gb_s
        return self.node1_pcie_gb_s / tot if tot > 0.0 else 0.5

    @property
    def node2_pcie_fraction(self) -> float:
        tot = self.node1_pcie_gb_s + self.node2_pcie_gb_s
        return self.node2_pcie_gb_s / tot if tot > 0.0 else 0.5

    def partition_motes(self, total_motes: int) -> Tuple[int, int]:
        n = int(total_motes)
        if n < 0:
            raise ValueError(f"total_motes must be non-negative, got {n}.")
        n1 = int(round(n * self.node1_ram_fraction))
        return n1, n - n1

    def selected_tile_format(
        self,
        *,
        os_reserve_gib_total: float = 19.0,
        prefer_hybrid_below_160: bool = False,
    ) -> str:
        res = float(os_reserve_gib_total)
        if res < 0.0:
            raise ValueError(f"os_reserve_gib_total must be non-negative, got {res}.")
        return auto_select_whole_brain_tile_mode(
            max(0.0, self.total_ram_gib - res),
            prefer_hybrid_below_160=prefer_hybrid_below_160,
        )


def format_dual_pc_sizing_report(cfg: DualPCRamConfig) -> str:
    rep = cfg.sizing_report()
    return (
        f"[DualPCRamConfig {rep['label']}] GPUs={rep['gpu_count']} "
        f"VRAM={rep['usable_hot_vram_gib']:.0f}GiB RAM={rep['usable_warm_ram_gib']:.0f}GiB "
        f"live={rep['live_capacity_neurons']:,} "
        f"phase1_17.08B={rep['fits_phase1_17_08b']} "
        f"whole_86.06B={rep['fits_whole_brain_86_06b']} "
        f"warm_ok={rep['warm_budget_ok']}"
    )
