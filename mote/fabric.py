# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Dual-socket split-QoS 5 Gbps white-matter LAN fabric (bounded frames, chunk-paced DMA)."""

from __future__ import annotations

import socket
import struct
import threading
import time
import zlib
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from mote.callosum import EpistemicQuestion

_HDR_STRUCT = struct.Struct("!BBHIII")  # magic, chan, flags, seq, payload_len, crc32
_RANK1_TRACT_STRUCT = struct.Struct("<BBHffI")  # 16 B: src_u8, dst_u8, tract_u16, proj_f32, gain_f32, tick_u32
_MAGIC = 0x4D  # 'M'
MAX_FRAME_BYTES = 16 * 1024 * 1024  # 16 MiB hard allocation guard against corrupt length headers
CH1_CHUNK_BYTES = 64 * 1024         # 64 KiB paced chunks prevent switch-buffer incast bursts


def pack_rank1_tract_projection(
    src_area: int,
    dst_area: int,
    tract_id: int,
    scalar_proj: float,
    gain: float,
    tick: int,
) -> bytes:
    """Pack a 16 B rank-1 inter-area white-matter scalar projection (v^T x_src) for Channel 0."""
    return _RANK1_TRACT_STRUCT.pack(
        int(src_area) & 0xFF,
        int(dst_area) & 0xFF,
        int(tract_id) & 0xFFFF,
        float(scalar_proj),
        float(gain),
        int(tick) & 0xFFFFFFFF,
    )


def unpack_rank1_tract_projection(payload: bytes) -> Dict[str, object]:
    """Unpack a 16 B rank-1 inter-area white-matter scalar projection packet."""
    if len(payload) != _RANK1_TRACT_STRUCT.size:
        raise ValueError(f"Expected 16 B rank-1 tract payload, got {len(payload)} B.")
    src_a, dst_a, tid, proj, gain, tick = _RANK1_TRACT_STRUCT.unpack(payload)
    return {
        "src_area": int(src_a),
        "dst_area": int(dst_a),
        "tract_id": int(tid),
        "scalar_proj": float(proj),
        "gain": float(gain),
        "tick": int(tick),
    }


def pack_frame(channel: int, seq: int, payload: bytes, flags: int = 0) -> bytes:
    if len(payload) > MAX_FRAME_BYTES:
        raise ValueError(f"Payload {len(payload)} exceeds MAX_FRAME_BYTES={MAX_FRAME_BYTES}.")
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    return _HDR_STRUCT.pack(_MAGIC, channel & 0xFF, flags & 0xFFFF, seq & 0xFFFFFFFF, len(payload), crc) + payload


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("Peer closed socket.")
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(sock: socket.socket) -> Tuple[int, int, int, bytes]:
    hdr = _recv_exact(sock, _HDR_STRUCT.size)
    magic, channel, flags, seq, length, expected_crc = _HDR_STRUCT.unpack(hdr)
    if magic != _MAGIC:
        raise ValueError(f"Bad frame magic: {magic:#x}")
    if length > MAX_FRAME_BYTES:
        raise ValueError(f"Frame length {length} exceeds MAX_FRAME_BYTES={MAX_FRAME_BYTES}.")
    payload = _recv_exact(sock, length)
    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise ValueError(f"CRC32 mismatch on channel {channel} seq {seq}")
    return channel, flags, seq, payload


class ThalamicDwellTracker:
    """Thread-safe minimum Up-State dwell tracker (`tau_dwell >= 10` ticks)."""

    def __init__(self, min_dwell_ticks: int = 10) -> None:
        self.min_dwell_ticks = int(min_dwell_ticks)
        self._resident_since: Dict[int, int] = {}
        self._lock = threading.Lock()

    def mark_loaded(self, col_id: int, tick: int) -> None:
        with self._lock:
            self._resident_since[int(col_id)] = int(tick)

    def can_evict(self, col_id: int, current_tick: int) -> bool:
        with self._lock:
            cid = int(col_id)
            if cid not in self._resident_since:
                return True
            return (int(current_tick) - self._resident_since[cid]) >= self.min_dwell_ticks

    def evict_if_eligible(self, col_id: int, current_tick: int) -> bool:
        with self._lock:
            cid = int(col_id)
            if cid not in self._resident_since:
                return True
            if (int(current_tick) - self._resident_since[cid]) >= self.min_dwell_ticks:
                self._resident_since.pop(cid, None)
                return True
            return False


class TokenBucketPacer:
    """Thread-safe Channel-1 ingress cap (`<= 350 MB/s`, bounded `256 KiB` burst)."""

    def __init__(self, rate_bytes_per_sec: float = 350_000_000.0, burst_bytes: float = 256_000.0) -> None:
        self.rate = float(rate_bytes_per_sec)
        self.burst = float(burst_bytes)
        self._tokens = float(burst_bytes)
        self._last = time.monotonic()
        self._lock = threading.Lock()

    def consume(self, nbytes: int) -> float:
        need = float(nbytes)
        with self._lock:
            now = time.monotonic()
            elapsed = max(0.0, now - self._last)
            self._last = now
            self._tokens = min(self.burst, self._tokens + elapsed * self.rate)
            if self._tokens >= need:
                self._tokens -= need
                return 0.0
            deficit = need - self._tokens
            self._tokens = 0.0
            wait_s = deficit / self.rate
            self._last = now + wait_s
        time.sleep(wait_s)
        return wait_s


@dataclass
class FabricStats:
    ch0_packets_sent: int = 0
    ch0_packets_recv: int = 0
    ch1_bytes_sent: int = 0
    ch1_bytes_recv: int = 0
    disconnect_questions: int = 0


def _tune_wave_socket(sock: socket.socket) -> None:
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        sock.setsockopt(socket.IPPROTO_IP, socket.IP_TOS, 0xB8)  # DSCP EF
    except OSError:
        pass


class DualSocketWhiteMatterFabric:
    """Isolated two-socket LAN fabric: Channel 0 priority waves + Channel 1 chunk-paced DMA."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        ch1_host: Optional[str] = None,
        ch1_cap_mb_s: float = 350.0,
        min_dwell_ticks: int = 10,
    ) -> None:
        self.host = host
        self.ch1_host = ch1_host or host
        self.dwell = ThalamicDwellTracker(min_dwell_ticks=min_dwell_ticks)
        self.pacer = TokenBucketPacer(rate_bytes_per_sec=ch1_cap_mb_s * 1_000_000.0)
        self.stats = FabricStats()
        self._srv0: Optional[socket.socket] = None
        self._srv1: Optional[socket.socket] = None
        self._c0: Optional[socket.socket] = None
        self._c1: Optional[socket.socket] = None
        self._seq0 = 0
        self._seq1 = 0
        self._lock0 = threading.Lock()
        self._lock1 = threading.Lock()

    def _drop_ch0(self) -> None:
        if self._c0 is not None:
            try:
                self._c0.close()
            except OSError:
                pass
            self._c0 = None

    def _drop_ch1(self) -> None:
        if self._c1 is not None:
            try:
                self._c1.close()
            except OSError:
                pass
            self._c1 = None

    def listen_ephemeral(self) -> Tuple[int, int]:
        s0 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s0.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s0.bind((self.host, 0))
        s0.listen(2)

        s1 = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s1.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s1.bind((self.ch1_host, 0))
        s1.listen(2)

        self._srv0, self._srv1 = s0, s1
        return s0.getsockname()[1], s1.getsockname()[1]

    def accept_pair(self) -> None:
        assert self._srv0 is not None and self._srv1 is not None
        c0, _ = self._srv0.accept()
        try:
            _tune_wave_socket(c0)
            c1, _ = self._srv1.accept()
        except OSError:
            c0.close()
            raise
        self._c0, self._c1 = c0, c1

    def connect_pair(self, port0: int, port1: int, timeout: float = 2.0) -> None:
        c0 = socket.create_connection((self.host, port0), timeout=timeout)
        try:
            _tune_wave_socket(c0)
            c1 = socket.create_connection((self.ch1_host, port1), timeout=timeout)
        except OSError:
            c0.close()
            raise
        self._c0, self._c1 = c0, c1

    def send_wave_ch0(self, payload: bytes) -> Optional[EpistemicQuestion]:
        if self._c0 is None:
            self.stats.disconnect_questions += 1
            return EpistemicQuestion("remote_lobe_offline", "ch0_wave_bus", 0, 1.0, 0)
        with self._lock0:
            if self._c0 is None:
                self.stats.disconnect_questions += 1
                return EpistemicQuestion("remote_lobe_offline", "ch0_wave_bus", 0, 1.0, 0)
            self._seq0 += 1
            frame = pack_frame(0, self._seq0, payload)
            try:
                self._c0.sendall(frame)
                self.stats.ch0_packets_sent += 1
                return None
            except OSError:
                self._drop_ch0()
                self.stats.disconnect_questions += 1
                return EpistemicQuestion("remote_lobe_offline", "ch0_wave_bus", 0, 1.0, self._seq0)

    def recv_wave_ch0(self) -> bytes:
        sock = self._c0
        if sock is None:
            raise ConnectionError("Channel 0 disconnected.")
        try:
            ch, _, _, payload = recv_frame(sock)
        except OSError:
            self._drop_ch0()
            raise
        if ch != 0:
            raise ValueError(f"Expected channel 0 frame, got {ch}")
        self.stats.ch0_packets_recv += 1
        return payload

    def send_rank1_tract_ch0(
        self,
        *,
        src_area: int,
        dst_area: int,
        tract_id: int,
        scalar_proj: float,
        gain: float,
        tick: int,
    ) -> Optional[EpistemicQuestion]:
        """Transmit a 16 B rank-1 white-matter scalar projection over priority Channel 0."""
        payload = pack_rank1_tract_projection(src_area, dst_area, tract_id, scalar_proj, gain, tick)
        return self.send_wave_ch0(payload)

    def recv_rank1_tract_ch0(self) -> Dict[str, object]:
        """Receive and unpack a 16 B rank-1 white-matter scalar projection from Channel 0."""
        return unpack_rank1_tract_projection(self.recv_wave_ch0())

    def send_dma_ch1(self, payload: bytes, col_id: int = -1, tick: int = 0) -> Optional[EpistemicQuestion]:
        """Chunk-pace bulk DMA in <= 64 KiB slices including header overhead."""
        if self._c1 is None:
            self.stats.disconnect_questions += 1
            return EpistemicQuestion("remote_lobe_offline", "ch1_dma_bus", 0, 1.0, 0)
        with self._lock1:
            if self._c1 is None:
                self.stats.disconnect_questions += 1
                return EpistemicQuestion("remote_lobe_offline", "ch1_dma_bus", 0, 1.0, 0)
            for off in range(0, len(payload), CH1_CHUNK_BYTES):
                chunk = payload[off : off + CH1_CHUNK_BYTES]
                self._seq1 += 1
                frame = pack_frame(1, self._seq1, chunk)
                self.pacer.consume(len(frame))
                try:
                    self._c1.sendall(frame)
                    self.stats.ch1_bytes_sent += len(chunk)
                except OSError:
                    self._drop_ch1()
                    self.stats.disconnect_questions += 1
                    return EpistemicQuestion("remote_lobe_offline", "ch1_dma_bus", 0, 1.0, self._seq1)
        if col_id >= 0:
            self.dwell.mark_loaded(col_id, tick)
        return None

    def recv_dma_ch1(self) -> bytes:
        sock = self._c1
        if sock is None:
            raise ConnectionError("Channel 1 disconnected.")
        try:
            ch, _, _, payload = recv_frame(sock)
        except OSError:
            self._drop_ch1()
            raise
        if ch != 1:
            raise ValueError(f"Expected channel 1 frame, got {ch}")
        self.stats.ch1_bytes_recv += len(payload)
        return payload

    def close(self) -> None:
        self._drop_ch0()
        self._drop_ch1()
        for srv in (self._srv0, self._srv1):
            if srv is not None:
                try:
                    srv.close()
                except OSError:
                    pass
        self._srv0 = self._srv1 = None
