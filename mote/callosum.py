# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Mapped binary odd/even 64 B CallosumSeqLock & EpistemicQuestion abstention objects."""

from __future__ import annotations

import math
import struct
import threading
import zlib
from dataclasses import dataclass
from typing import Optional, Tuple

import torch

# Exact 64 B cache-line binary layout:
#   offset  0: uint64 seq            (8 B, odd=writer active, even=quiescent)
#   offset  8: uint32 tick           (4 B, exact integer up to 4.29B ticks = 3.4 years @ 40 Hz)
#   offset 12: uint16 orthant_mask   (2 B, {+1,-1}^4 bitmask)
#   offset 14: uint16 orthant_count  (2 B)
#   offset 16: 9 x float32           (36 B: qw,qx,qy,qz, sigma_bilat, e_cons, e_diss, urgency, extra)
#   offset 52: uint32 generation     (4 B)
#   offset 56: uint32 reserved       (4 B)
#   offset 60: uint32 crc32          (4 B, CRC32 over bytes 8..59 — zero float32 precision blindness!)
_CACHELINE_BYTES = 64
_SEQ_STRUCT = struct.Struct("<Q")
_PAYLOAD_STRUCT = struct.Struct("<IHH9fII")
_CRC_STRUCT = struct.Struct("<I")


def seqlock_accept(seq_begin: int, seq_end: int) -> bool:
    return (seq_begin & 1) == 0 and (seq_begin == seq_end)


@dataclass(frozen=True)
class EpistemicQuestion:
    """First-class structured abstention object emitted when uncertainty exceeds threshold."""

    why_syndrome: str
    what_anchor: str
    where_area: int
    sigma_bilat: float
    tick: int


@dataclass(frozen=True)
class CallosumSnapshot:
    """Immutable 64 B atomic snapshot published across H_L <-> H_R and CPU executive."""

    generation: int
    seq: int
    su2_chord: Tuple[float, float, float, float]
    sigma_bilat: float
    orthant_mask: int
    orthant_count: int
    helmholtz_consonance: float
    helmholtz_dissonance: float
    motivator_urgency: float
    tick: int
    crc32: int

    def compute_crc32(self) -> int:
        qw, qx, qy, qz = self.su2_chord
        body = _PAYLOAD_STRUCT.pack(
            int(self.tick) & 0xFFFFFFFF,
            int(self.orthant_mask) & 0xFFFF,
            int(self.orthant_count) & 0xFFFF,
            float(qw),
            float(qx),
            float(qy),
            float(qz),
            float(self.sigma_bilat),
            float(self.helmholtz_consonance),
            float(self.helmholtz_dissonance),
            float(self.motivator_urgency),
            0.0,
            int(self.generation) & 0xFFFFFFFF,
            0,
        )
        return zlib.crc32(body) & 0xFFFFFFFF

    def is_valid(self, tol: float = 1e-3) -> bool:
        qw, qx, qy, qz = self.su2_chord
        q_norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if abs(q_norm - 1.0) > tol:
            return False
        return self.compute_crc32() == (int(self.crc32) & 0xFFFFFFFF)


class CallosumSeqLock:
    """Primary zero-sync-stall odd/even SeqLock guarding a 64 B pinned binary cache line.

    CRC32 covers the integer `tick`, `generation`, `orthant_mask`, and bounded `float32`
    fields identically at tick 1 and tick 1,000,000,000 (no float32 checksum blindness).
    """

    def __init__(self, pin_memory: Optional[bool] = None) -> None:
        use_pin = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
        self._lock = threading.Lock()
        self._buf = torch.zeros((_CACHELINE_BYTES,), dtype=torch.uint8, pin_memory=use_pin)
        self._mv = memoryview(self._buf.numpy())
        self.pin_memory = use_pin
        self.published_count = 0
        self.accepted_reads = 0
        self.dropped_reads = 0
        self.torn_checksum_failures = 0
        # Seed quiescent generation 0 with unit quaternion [1, 0, 0, 0]
        self.publish(
            su2_chord=(1.0, 0.0, 0.0, 0.0),
            sigma_bilat=0.0,
            orthant_mask=0,
            helmholtz_consonance=1.0,
            helmholtz_dissonance=0.0,
            motivator_urgency=0.0,
            tick=0,
        )

    @property
    def nbytes(self) -> int:
        return int(self._buf.numel())

    def publish(
        self,
        *,
        su2_chord: Tuple[float, float, float, float],
        sigma_bilat: float,
        orthant_mask: int,
        helmholtz_consonance: float,
        helmholtz_dissonance: float,
        motivator_urgency: float,
        tick: int,
    ) -> CallosumSnapshot:
        """Atomically publish a binary 64 B snapshot and return it directly."""
        qw, qx, qy, qz = (float(x) for x in su2_chord)
        nrm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if nrm > 1e-9:
            qw, qx, qy, qz = qw / nrm, qx / nrm, qy / nrm, qz / nrm
        else:
            qw, qx, qy, qz = 1.0, 0.0, 0.0, 0.0
        omask = int(orthant_mask) & 0xFFFF
        ocount = int(omask.bit_count())
        tick_u = int(tick) & 0xFFFFFFFF

        with self._lock:
            cur_seq = _SEQ_STRUCT.unpack_from(self._mv, 0)[0]
            odd_seq = cur_seq + 1
            even_seq = cur_seq + 2
            gen = (even_seq >> 1) & 0xFFFFFFFF
            _SEQ_STRUCT.pack_into(self._mv, 0, odd_seq)
            body = _PAYLOAD_STRUCT.pack(
                tick_u,
                omask,
                ocount,
                qw,
                qx,
                qy,
                qz,
                float(sigma_bilat),
                float(helmholtz_consonance),
                float(helmholtz_dissonance),
                float(motivator_urgency),
                0.0,
                gen,
                0,
            )
            crc = zlib.crc32(body) & 0xFFFFFFFF
            self._mv[8:60] = body
            _CRC_STRUCT.pack_into(self._mv, 60, crc)
            _SEQ_STRUCT.pack_into(self._mv, 0, even_seq)
            self.published_count += 1

        # Read back exact float32-quantized tuple so caller matches wire bytes
        unpacked = _PAYLOAD_STRUCT.unpack(body)
        return CallosumSnapshot(
            generation=int(unpacked[12]),
            seq=int(even_seq),
            su2_chord=(unpacked[3], unpacked[4], unpacked[5], unpacked[6]),
            sigma_bilat=unpacked[7],
            orthant_mask=int(unpacked[1]),
            orthant_count=int(unpacked[2]),
            helmholtz_consonance=unpacked[8],
            helmholtz_dissonance=unpacked[9],
            motivator_urgency=unpacked[10],
            tick=int(unpacked[0]),
            crc32=crc,
        )

    def read_watch(self) -> Optional[CallosumSnapshot]:
        """Lock-free 64 B snapshot read; returns None immediately if a writer straddled the read."""
        s1 = _SEQ_STRUCT.unpack_from(self._mv, 0)[0]
        if (s1 & 1) != 0:
            self.dropped_reads += 1
            return None
        raw = bytes(self._mv[8:64])
        s2 = _SEQ_STRUCT.unpack_from(self._mv, 0)[0]
        if not seqlock_accept(s1, s2):
            self.dropped_reads += 1
            return None
        body = raw[:52]
        expected_crc = _CRC_STRUCT.unpack_from(raw, 52)[0]
        actual_crc = zlib.crc32(body) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            self.torn_checksum_failures += 1
            return None
        vals = _PAYLOAD_STRUCT.unpack(body)
        snap = CallosumSnapshot(
            generation=int(vals[12]),
            seq=int(s1),
            su2_chord=(vals[3], vals[4], vals[5], vals[6]),
            sigma_bilat=vals[7],
            orthant_mask=int(vals[1]),
            orthant_count=int(vals[2]),
            helmholtz_consonance=vals[8],
            helmholtz_dissonance=vals[9],
            motivator_urgency=vals[10],
            tick=int(vals[0]),
            crc32=actual_crc,
        )
        if not snap.is_valid():
            self.torn_checksum_failures += 1
            return None
        self.accepted_reads += 1
        return snap
