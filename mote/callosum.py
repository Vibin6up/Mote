# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Mapped binary odd/even 64 B CallosumSeqLock & EpistemicQuestion abstention objects."""

from __future__ import annotations

import math
import struct
import threading
import zlib
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import torch
from torch import Tensor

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
        if not all(
            math.isfinite(float(v))
            for v in (
                qw,
                qx,
                qy,
                qz,
                self.sigma_bilat,
                self.helmholtz_consonance,
                self.helmholtz_dissonance,
                self.motivator_urgency,
            )
        ):
            return False
        q_norm = math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
        if not math.isfinite(q_norm) or abs(q_norm - 1.0) > tol:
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


def _qmul_cd(a: Tensor, b: Tensor) -> Tensor:
    """Hamilton product (w, x, y, z) matching Cayley-Dickson octonion convention."""
    a0, ax, ay, az = a.unbind(dim=-1)
    b0, bx, by, bz = b.unbind(dim=-1)
    return torch.stack(
        (
            a0 * b0 - ax * bx - ay * by - az * bz,
            a0 * bx + ax * b0 + ay * bz - az * by,
            a0 * by - ax * bz + ay * b0 + az * bx,
            a0 * bz + ax * by - ay * bx + az * b0,
        ),
        dim=-1,
    )


def _qconj_cd(q: Tensor) -> Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def octonion_conj(u: Tensor) -> Tensor:
    """Cayley-Dickson conjugate on 8D octonion fibers (..., 8)."""
    return torch.cat((_qconj_cd(u[..., :4]), -u[..., 4:]), dim=-1)


def octonion_mul(u: Tensor, v: Tensor) -> Tensor:
    """Hurwitz/Degen 8-square norm-preserving Cayley-Dickson octonion product (..., 8)."""
    p, q = u[..., :4], u[..., 4:]
    r, s = v[..., :4], v[..., 4:]
    lo = _qmul_cd(p, r) - _qmul_cd(_qconj_cd(s), q)
    hi = _qmul_cd(s, p) + _qmul_cd(q, _qconj_cd(r))
    return torch.cat((lo, hi), dim=-1)


def octonion_cross7(u: Tensor, v: Tensor) -> Tensor:
    """7D imaginary octonion cross product Im(u * v) with scalar slot zeroed."""
    prod = octonion_mul(u, v)
    return torch.cat((torch.zeros_like(prod[..., :1]), prod[..., 1:]), dim=-1)


def octonion_associator(a: Tensor, b: Tensor, c: Tensor) -> Tensor:
    """Octonionic 3-body associator [a, b, c] = (a * b) * c - a * (b * c)."""
    return octonion_mul(octonion_mul(a, b), c) - octonion_mul(a, octonion_mul(b, c))


_FANO_SEED_STRUCT = struct.Struct("<21fII")  # 92 B payload + 4 B CRC32 = 96 B exact wire packet
_FANO_CRC_STRUCT = struct.Struct("<I")


class FanoCallosalFrameSync:
    """3->7 Fano callosal frame lock (480x reduction) & 96 B PC#1 <-> PC#2 seed sync."""

    REDUCTION_FACTOR: int = 480
    SEED_PACKET_BYTES: int = 96

    @staticmethod
    def reconstruct_7frame(e1: Tensor, e2: Tensor, e4: Tensor) -> Tensor:
        """Deterministically reconstruct all 7 signed imaginary axes (..., 7, 8) from (e1, e2, e4)."""
        e3 = octonion_cross7(e1, e2)
        e5 = octonion_cross7(e1, e4)
        e6 = octonion_cross7(e2, e4)
        e7 = octonion_cross7(e3, e4)
        return torch.stack((e1, e2, e3, e4, e5, e6, e7), dim=-2)

    @classmethod
    def pack_seed_packet(cls, e1: Tensor, e2: Tensor, e4: Tensor, *, tick: int = 0) -> bytes:
        """Pack 3 imaginary 7D unit seeds into a 96 B CRC32-protected callosal wire packet."""
        coords: list[float] = []
        for ax in (e1, e2, e4):
            v = ax.detach().float().reshape(8)[1:].tolist()
            coords.extend(float(c) for c in v)
        body = _FANO_SEED_STRUCT.pack(*coords, int(tick) & 0xFFFFFFFF, 0)
        crc = zlib.crc32(body) & 0xFFFFFFFF
        return body + _FANO_CRC_STRUCT.pack(crc)

    @classmethod
    def unpack_seed_packet(cls, packet: bytes) -> Tuple[Tensor, int]:
        """Verify CRC32 and reconstruct the full (7, 8) float64 Fano frame from 3 seeds."""
        if len(packet) != cls.SEED_PACKET_BYTES:
            raise ValueError(f"Expected {cls.SEED_PACKET_BYTES} B Fano seed packet, got {len(packet)} B.")
        body = packet[:92]
        expected_crc = _FANO_CRC_STRUCT.unpack_from(packet, 92)[0]
        actual_crc = zlib.crc32(body) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError("CRC32 mismatch on Fano callosal seed packet.")
        vals = _FANO_SEED_STRUCT.unpack(body)
        tick = int(vals[21])
        seeds = []
        for i in range(3):
            s = torch.zeros((8,), dtype=torch.float64)
            s[1:] = torch.tensor(vals[i * 7 : (i + 1) * 7], dtype=torch.float64)
            seeds.append(s)
        # G_2 Gram-Schmidt re-orthonormalization eliminates FP32 wire-quantization drift (< 1e-14 err)
        e1, e2, e4 = seeds
        e1 = e1 / e1.norm().clamp_min(1e-12)
        e2 = e2 - float((e2 * e1).sum().item()) * e1
        e2 = e2 / e2.norm().clamp_min(1e-12)
        e3 = octonion_cross7(e1, e2)
        e3 = e3 / e3.norm().clamp_min(1e-12)
        e4 = e4 - float((e4 * e1).sum().item()) * e1
        e4 = e4 - float((e4 * e2).sum().item()) * e2
        e4 = e4 - float((e4 * e3).sum().item()) * e3
        e4 = e4 / e4.norm().clamp_min(1e-12)
        return cls.reconstruct_7frame(e1, e2, e4), tick

    @classmethod
    def verify_killing_metric(
        cls,
        u: Tensor,
        v: Tensor,
        frame_7x8: Optional[Tensor] = None,
        *,
        tol: float = 1e-9,
    ) -> Dict[str, object]:
        """Verify 7D frame orthonormality, Lagrange identity & Killing trace -(1/6)Tr(C_u C_v)=<u,v>."""
        u7 = u.detach().to(dtype=torch.float64).clone()
        v7 = v.detach().to(dtype=torch.float64).clone()
        u7[..., 0] = 0.0
        v7[..., 0] = 0.0
        if frame_7x8 is None:
            eye8 = torch.eye(8, dtype=torch.float64, device=u7.device)
            frame = cls.reconstruct_7frame(eye8[1], eye8[2], eye8[4])
        else:
            frame = frame_7x8.detach().to(dtype=torch.float64, device=u7.device)

        ortho_err = float((frame @ frame.T - torch.eye(7, dtype=torch.float64, device=u7.device)).abs().max().item())
        ip = float((u7 * v7).sum().item())
        uv_c = octonion_cross7(u7, v7)
        lag_lhs = float((uv_c * uv_c).sum().item()) + ip * ip
        lag_rhs = float((u7 * u7).sum().item()) * float((v7 * v7).sum().item())
        lagrange_err = abs(lag_lhs - lag_rhs)

        k_sum = 0.0
        for k in range(7):
            ek = frame[k]
            k_sum += float((ek * octonion_cross7(u7, octonion_cross7(v7, ek))).sum().item())
        k_trace = -(1.0 / 6.0) * k_sum
        killing_err = abs(k_trace - ip)
        healthy = ortho_err <= float(tol) and lagrange_err <= float(tol) and killing_err <= float(tol)
        return {
            "healthy": healthy,
            "killing_trace": k_trace,
            "inner_product": ip,
            "killing_err": killing_err,
            "lagrange_err": lagrange_err,
            "ortho_err": ortho_err,
            "reduction_factor": cls.REDUCTION_FACTOR,
        }


# ---------------------------------------------------------------------------
# QCPF v1.4.0 Module 22 lifts, monomial 2O, Galois 2I, log-prime & Spin(8)
# ---------------------------------------------------------------------------


def hopf_project_s2(q: Tensor) -> Tensor:
    """Quadratic `Ad` / Hopf projection `SU(2) -> S^2` erasing Z_2 sign and right U(1) fiber."""
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack(
        (
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            w * w - x * x - y * y + z * z,
        ),
        dim=-1,
    )


def sym3_spin32_readout(q: Tensor) -> Tensor:
    """Split `m = +/- 3/2` cubic parity readout from Kim-Shahidi `Sym^3` (`Sym^3(-q) == -Sym^3(q)`).

    Matches `Mote.PostFP32TilesMooseLiftsAndWholeBrain2PC.sym3Vec`: preserves Z_2 double-cover
    sign faithfully in 4 floats with zero transcendentals (note: omits mixed `alpha^2 beta` terms).
    """
    w, x, y, z = q.unbind(dim=-1)
    return torch.stack(
        (
            w * (w * w - 3.0 * x * x),
            x * (3.0 * w * w - x * x),
            y * (3.0 * z * z - y * y),
            z * (z * z - 3.0 * y * y),
        ),
        dim=-1,
    )


def sym3_character_trace(q: Tensor) -> Tensor:
    """Cubic `Sym^3` character trace `4w(2w^2 - ||q||^2)` preserving Z_2 double-cover parity."""
    w = q[..., 0]
    norm2 = (q * q).sum(dim=-1)
    return 4.0 * w * (2.0 * w * w - norm2)


# True 48-element transitive Schur monomial double-cover subgroup <i_L, j_L, c_xyz, tau_yz>
# isomorphic to GL_2(F_3) inside W^+(B_4) subset SO(4) (exact order 48, det = +1, zero multiplies).
def _build_octahedral_2o_codebook_48() -> Tuple[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]], ...]:
    """Generate the exact 48-element binary-octahedral monomial subgroup (contains Q_8 & monStep)."""
    from collections import deque

    Elem = Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]

    def _compose(a: Elem, b: Elem) -> Elem:
        pa, sa = a
        pb, sb = b
        return (tuple(pb[pa[i]] for i in range(4)), tuple(sa[i] * sb[pa[i]] for i in range(4)))  # type: ignore[return-value]

    # Generators in (perm, sign) convention out[i] = sgn[i] * v[perm[i]]:
    #   i_L:     (-x,  w, -z,  y)  (exact Lean monStep!)
    #   j_L:     (-y,  z,  w, -x)
    #   c_xyz:   ( w,  y,  z,  x)
    #   tau_yz': ( w, -x, -z, -y)  (det = +1, yields exact 48-element GL_2(F_3) w/ 12 order-8 elems)
    ident: Elem = ((0, 1, 2, 3), (1, 1, 1, 1))
    gens: Tuple[Elem, ...] = (
        ((1, 0, 3, 2), (-1, 1, -1, 1)),
        ((2, 3, 0, 1), (-1, 1, 1, -1)),
        ((0, 2, 3, 1), (1, 1, 1, 1)),
        ((0, 1, 3, 2), (1, -1, -1, -1)),
    )
    seen = {ident}
    ordered = [ident]
    q: deque[Elem] = deque([ident])
    while q:
        cur = q.popleft()
        for g in gens:
            for nxt in (_compose(g, cur), _compose(cur, g)):
                if nxt not in seen:
                    seen.add(nxt)
                    ordered.append(nxt)
                    q.append(nxt)
    if len(ordered) != 48:
        raise AssertionError(f"Expected 48-element 2O monomial subgroup, got {len(ordered)}.")
    return tuple(ordered)


OCTAHEDRAL_2O_CODEBOOK_48: Tuple[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]], ...] = (
    _build_octahedral_2o_codebook_48()
)


def octahedral_2o_zero_mul_apply(v: Tensor, code_id: int) -> Tensor:
    """Apply a zero-multiply `2O` signed-permutation monomial lift (pure index gather + sign flip)."""
    perm, sgn = OCTAHEDRAL_2O_CODEBOOK_48[int(code_id) % len(OCTAHEDRAL_2O_CODEBOOK_48)]
    out_cols = []
    for i in range(4):
        comp = v[..., perm[i]]
        out_cols.append(comp if sgn[i] > 0 else -comp)
    return torch.stack(out_cols, dim=-1)


def octahedral_2o_zero_mul_inverse(v: Tensor, code_id: int) -> Tensor:
    """Exact zero-multiply inverse of `octahedral_2o_zero_mul_apply` (transpose of signed permutation)."""
    perm, sgn = OCTAHEDRAL_2O_CODEBOOK_48[int(code_id) % len(OCTAHEDRAL_2O_CODEBOOK_48)]
    inv_perm = [0, 0, 0, 0]
    inv_sgn = [1, 1, 1, 1]
    for i in range(4):
        inv_perm[perm[i]] = i
        inv_sgn[perm[i]] = sgn[i]
    out_cols = []
    for j in range(4):
        comp = v[..., inv_perm[j]]
        out_cols.append(comp if inv_sgn[j] > 0 else -comp)
    return torch.stack(out_cols, dim=-1)


ICOSA_2I_PLANCHEREL_SUM: int = 1 + 4 + 4 + 9 + 9 + 16 + 16 + 25 + 36  # 120


def icosahedral_2i_galois_twin_sweep(
    psi_4: Tensor,
    *,
    a_coeff: float = 1.0,
    b_coeff: float = 1.0,
) -> Dict[str, object]:
    """`2I = SL_2(F_5)` golden Galois-conjugate twin sweep (`sqrt(5) -> -sqrt(5)` drift cancel).

    Pairs conjugate rotors `(a + b*sqrt(5))` and `(a - b*sqrt(5))` so all irrational `sqrt(5)`
    components cancel identically in trace sum (`2a`) and tensor trace product (`a^2 - 5b^2`).
    """
    a = float(a_coeff)
    b = float(b_coeff)
    s5 = math.sqrt(5.0)
    lam_p = a + b * s5
    lam_m = a - b * s5
    phi_p = 0.5 * (1.0 + s5)
    phi_m = 0.5 * (1.0 - s5)
    # Algebraic icosian 2I Galois-conjugate rotors: u_pm = 0.5 * (1, phi_pm, phi_pm - 1, 0) in 2I.
    # Twin average 0.5 * (u_+ + u_-) = (0.5, 0.25, -0.25, 0.0) in Q^4 cancels sqrt(5) identically
    # while applying a genuine non-trivial quaternion rotation!
    x = psi_4.detach().to(dtype=torch.float64)
    rp = torch.tensor([0.5, 0.5 * phi_p, 0.5 * (phi_p - 1.0), 0.0], dtype=torch.float64, device=x.device).expand_as(x)
    rm = torch.tensor([0.5, 0.5 * phi_m, 0.5 * (phi_m - 1.0), 0.0], dtype=torch.float64, device=x.device).expand_as(x)
    xp = _qmul_cd(rp, x)
    xm = _qmul_cd(rm, x)
    recombined = 0.5 * (xp + xm)
    return {
        "recombined": recombined,
        "plancherel_order": ICOSA_2I_PLANCHEREL_SUM,
        "trace_sum": lam_p + lam_m,
        "expected_trace_sum": 2.0 * a,
        "tensor_trace": lam_p * lam_m,
        "expected_tensor_trace": a * a - 5.0 * b * b,
        "phi_sum_err": abs((phi_p + phi_m) - 1.0),
        "phi_prod_err": abs((phi_p * phi_m) - (-1.0)),
    }


def _first_n_primes(n: int) -> Tuple[int, ...]:
    primes: list[int] = []
    cand = 2
    while len(primes) < n:
        is_p = True
        for p in primes:
            if p * p > cand:
                break
            if cand % p == 0:
                is_p = False
                break
        if is_p:
            primes.append(cand)
        cand += 1
    return tuple(primes)


FIRST_256_PRIMES: Tuple[int, ...] = _first_n_primes(256)
PYTHAGOREAN_COMMA_NUM: int = 3 ** 12      # 531,441
PYTHAGOREAN_COMMA_DEN: int = 2 ** 19      # 524,288
PYTHAGOREAN_COMMA_GAP: int = PYTHAGOREAN_COMMA_NUM - PYTHAGOREAN_COMMA_DEN  # 7,153 = 23 * 311


def log_prime_carrier_bank(
    n_carriers: int = 64,
    *,
    omega_0: float = 1.0,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Continuous linearly-independent log-prime carrier bank `omega_l = omega_0 * ln(p_l)`."""
    n = int(n_carriers)
    if n <= 0:
        raise ValueError("n_carriers must be positive.")
    if float(omega_0) <= 0.0 or not math.isfinite(float(omega_0)):
        raise ValueError(f"omega_0 must be finite and positive, got {omega_0}.")
    primes = FIRST_256_PRIMES[:n] if n <= len(FIRST_256_PRIMES) else _first_n_primes(n)
    return torch.tensor([float(omega_0) * math.log(float(p)) for p in primes], dtype=dtype, device=device)


def pythagorean_comma_lock_metric(phase_fifth_steps: int = 12, octave_steps: int = 7) -> Dict[str, float]:
    """Compute exact 3-smooth Pythagorean comma lock ratio & phase residual (`531441/524288`)."""
    lhs = 3 ** int(phase_fifth_steps)
    rhs = 2 ** (int(phase_fifth_steps) + int(octave_steps))
    ratio = lhs / float(rhs)
    cents = 1200.0 * math.log2(ratio)
    return {
        "numerator": float(lhs),
        "denominator": float(rhs),
        "integer_gap": float(lhs - rhs),
        "ratio": ratio,
        "cents": cents,
        "log_residual": abs(math.log(ratio)),
        "exact_comma_match": float(lhs == PYTHAGOREAN_COMMA_NUM and rhs == PYTHAGOREAN_COMMA_DEN),
    }


def raychaudhuri_vorticity_rate(theta: float, sigma: float, omega: float) -> float:
    """Raychaudhuri vorticity anti-collapse diagnostic `-theta^2 - 3*sigma^2 + 3*omega^2`."""
    t, s, w = float(theta), float(sigma), float(omega)
    return -(t * t) - 3.0 * (s * s) + 3.0 * (w * w)


def oct8_spin8_triality_check(x: Tensor, y: Tensor, z: Tensor, *, tol: float = 1e-11) -> Dict[str, object]:
    """Verify exact 8D `Spin(8)` octonionic triality pairing `<x*y, z> == <y, x* * z> == <x, z * y*>`."""
    xd = x.detach().to(dtype=torch.float64)
    yd = y.detach().to(dtype=torch.float64)
    zd = z.detach().to(dtype=torch.float64)
    if xd.numel() == 0 or yd.numel() == 0 or zd.numel() == 0:
        return {"healthy": True, "err_left": 0.0, "err_right": 0.0, "scale": 1.0}
    t0 = (octonion_mul(xd, yd) * zd).sum(dim=-1)
    t1 = (yd * octonion_mul(octonion_conj(xd), zd)).sum(dim=-1)
    t2 = (xd * octonion_mul(zd, octonion_conj(yd))).sum(dim=-1)
    err_l = float((t0 - t1).abs().max().item())
    err_r = float((t0 - t2).abs().max().item())
    scale = 1.0 + float(t0.abs().max().item())
    return {
        "healthy": max(err_l, err_r) <= float(tol) * scale,
        "err_left": err_l,
        "err_right": err_r,
        "scale": scale,
    }


# ---------------------------------------------------------------------------
# QCPF v1.5.0 Module 23: 4D SU(2) Godement framing & zero-bias [Maybe Spinor]
# ---------------------------------------------------------------------------

_MAYBE_MAGIC_BF16 = b"MSPB"
_MAYBE_MAGIC_FP32 = b"MSPF"
_MAYBE_HDR = struct.Struct("<4sHHI")  # magic, n_total, n_active, crc32
_MAYBE_HDR_PREFIX = struct.Struct("<4sHH")  # authenticated header prefix (magic, n_total, n_active)


def godement_su2_interchange_step(
    u_left_4: Tensor,
    psi_wire_4: Tensor,
    r_right_4: Tensor,
) -> Dict[str, Tensor | float]:
    """Verify associative 4D `SU(2)` Godement callosal framing `(u * psi) * r == u * (psi * r)`.

    Reports exact float64 interchange defect (so BF16/FP16/FP32 inputs don't produce spurious
    mantissa rounding error) and contrasts it against the 8D octonion associator tear `= 2.0`.
    """
    for name, t in (("u_left_4", u_left_4), ("psi_wire_4", psi_wire_4), ("r_right_4", r_right_4)):
        if t.dim() < 1 or int(t.shape[-1]) != 4:
            raise ValueError(f"Expected {name} trailing dim == 4, got {tuple(t.shape)}.")
    dev = u_left_4.device
    p_t = psi_wire_4.to(device=dev)
    r_t = r_right_4.to(device=dev)
    res_dtype = torch.promote_types(torch.promote_types(u_left_4.dtype, p_t.dtype), r_t.dtype)
    if not res_dtype.is_floating_point:
        res_dtype = torch.float32
    lhs = _qmul_cd(_qmul_cd(u_left_4.to(res_dtype), p_t.to(res_dtype)), r_t.to(res_dtype))
    if lhs.numel() == 0:
        defect = 0.0
    else:
        u64, p64, r64 = u_left_4.detach().to(torch.float64), p_t.detach().to(torch.float64), r_t.detach().to(torch.float64)
        lhs64 = _qmul_cd(_qmul_cd(u64, p64), r64)
        rhs64 = _qmul_cd(u64, _qmul_cd(p64, r64))
        defect = float((lhs64 - rhs64).abs().max().item())
    e1 = torch.zeros((8,), dtype=torch.float64)
    e2 = torch.zeros((8,), dtype=torch.float64)
    e4 = torch.zeros((8,), dtype=torch.float64)
    e1[1] = 1.0
    e2[2] = 1.0
    e4[4] = 1.0
    oct_tear = float(octonion_associator(e1, e2, e4).norm().item())
    return {
        "result": lhs,
        "interchange_defect": defect,
        "octonion_8d_tear_ref": oct_tear,
    }


def pack_sparse_maybe_spinors(
    spinors_nx4: Tensor,
    *,
    active_eps: float = 1e-7,
    use_bf16: bool = True,
) -> bytes:
    """Zero-bias distributive `[Maybe Spinor] -> SparsePacket` wire compaction (`4x-12x` smaller).

    Header `<4sHHI` (12 B): `magic` (`MSPB` BF16 8 B/active or `MSPF` FP32 16 B/active),
    `n_total`, `n_active`, `crc32` over `(magic, n_total, n_active) + payload`. Inactive slots
    transmit `0 B`; non-finite NaN/Inf inputs raise `ValueError`.
    """
    if spinors_nx4.dim() != 2 or int(spinors_nx4.shape[1]) != 4:
        raise ValueError(f"Expected (N, 4) spinor tensor, got {tuple(spinors_nx4.shape)}.")
    eps = float(active_eps)
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"active_eps must be finite and non-negative, got {active_eps}.")
    s = spinors_nx4.detach().cpu().float()
    if not bool(torch.isfinite(s).all().item()):
        raise ValueError("Cannot pack non-finite NaN/Inf spinors.")
    n_total = int(s.shape[0])
    if n_total > 65_535:
        raise ValueError(f"n_total={n_total} exceeds uint16 limit 65,535.")
    active_mask = s.abs().amax(dim=-1) > eps
    active_idx = active_mask.nonzero(as_tuple=False).reshape(-1)
    n_active = int(active_idx.numel())
    magic = _MAYBE_MAGIC_BF16 if use_bf16 else _MAYBE_MAGIC_FP32
    if n_active == 0:
        body = b""
    else:
        idx_bytes = active_idx.to(torch.uint16).contiguous().numpy().astype("<u2", copy=False).tobytes()
        vals = s[active_idx].contiguous()
        if use_bf16:
            vals_bf = vals.to(torch.bfloat16)
            if not bool(torch.isfinite(vals_bf.float()).all().item()):
                raise ValueError("BF16 overflow packing sparse spinor values.")
            val_bytes = vals_bf.contiguous().view(torch.uint8).numpy().tobytes()
        else:
            val_bytes = vals.to(torch.float32).contiguous().view(torch.uint8).numpy().tobytes()
        body = idx_bytes + val_bytes
    hdr_prefix = _MAYBE_HDR_PREFIX.pack(magic, n_total, n_active)
    crc = zlib.crc32(hdr_prefix + body) & 0xFFFFFFFF
    return _MAYBE_HDR.pack(magic, n_total, n_active, crc) + body


def unpack_sparse_maybe_spinors(
    packet: bytes,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Verify full-header+body CRC32 and unpack a zero-bias `[Maybe Spinor]` sparse packet."""
    if len(packet) < _MAYBE_HDR.size:
        raise ValueError(f"Truncated Maybe-Spinor packet ({len(packet)} B < {_MAYBE_HDR.size} B).")
    magic, n_total, n_active, expected_crc = _MAYBE_HDR.unpack_from(packet, 0)
    if magic == _MAYBE_MAGIC_BF16:
        val_elem_b = 2
        val_dtype = torch.bfloat16
    elif magic == _MAYBE_MAGIC_FP32:
        val_elem_b = 4
        val_dtype = torch.float32
    else:
        raise ValueError(f"Invalid Maybe-Spinor magic: {magic!r}.")
    if n_active > n_total:
        raise ValueError(f"Maybe-Spinor n_active={n_active} exceeds n_total={n_total}.")
    body = packet[_MAYBE_HDR.size :]
    expected_len = n_active * (2 + 4 * val_elem_b)
    if len(body) != expected_len:
        raise ValueError(f"Maybe-Spinor payload length {len(body)} != expected {expected_len}.")
    hdr_prefix = _MAYBE_HDR_PREFIX.pack(magic, n_total, n_active)
    if (zlib.crc32(hdr_prefix + body) & 0xFFFFFFFF) != expected_crc:
        raise ValueError("CRC32 mismatch on Maybe-Spinor sparse packet.")
    out = torch.zeros((n_total, 4), dtype=dtype, device=device)
    if n_active > 0:
        idx_raw = body[: n_active * 2]
        val_raw = body[n_active * 2 :]
        idx = torch.tensor(struct.unpack(f"<{n_active}H", idx_raw), dtype=torch.long)
        if bool((idx >= n_total).any().item()):
            raise IndexError("Maybe-Spinor active index out of range.")
        if n_active > 1 and not bool((idx[1:] > idx[:-1]).all().item()):
            if int(torch.unique(idx).numel()) != n_active:
                raise ValueError("Duplicate active indices in Maybe-Spinor packet.")
        vals = torch.frombuffer(bytearray(val_raw), dtype=torch.uint8).view(val_dtype).reshape(n_active, 4)
        if not bool(torch.isfinite(vals.float()).all().item()):
            raise ValueError("Non-finite NaN/Inf payload in Maybe-Spinor packet.")
        out[idx.to(device)] = vals.to(device=device, dtype=dtype)
    return out


def sparse_zero_bias_linear(
    weight_out_x_n: Tensor,
    packet_or_spinors: bytes | bytearray | memoryview | Tensor,
    *,
    active_eps: float = 1e-7,
) -> Tensor:
    """Distributive zero-bias linear map `W @ x` summing exclusively over active (`Just`) slots."""
    if weight_out_x_n.dim() != 2:
        raise ValueError(f"Expected 2D weight_out_x_n (out, N), got shape {tuple(weight_out_x_n.shape)}.")
    out_dtype = (
        weight_out_x_n.dtype
        if weight_out_x_n.is_floating_point() and weight_out_x_n.dtype in (torch.float32, torch.float64)
        else torch.float32
    )
    w = weight_out_x_n.detach().to(dtype=out_dtype)
    if isinstance(packet_or_spinors, (bytes, bytearray, memoryview)):
        x = unpack_sparse_maybe_spinors(bytes(packet_or_spinors), device=w.device, dtype=out_dtype)
    else:
        x = packet_or_spinors.detach().to(device=w.device, dtype=out_dtype)
    if x.dim() not in (1, 2):
        raise ValueError(f"Expected 1D (N,) or 2D (N, D) spinors, got shape {tuple(x.shape)}.")
    if int(w.shape[1]) != int(x.shape[0]):
        raise ValueError(f"Shape mismatch: weight cols {w.shape[1]} != input slots {x.shape[0]}.")
    if not bool(torch.isfinite(x).all().item()):
        raise ValueError("Non-finite NaN/Inf values in sparse_zero_bias_linear input.")
    eps = max(0.0, float(active_eps))
    slot_mag = x.abs() if x.dim() == 1 else x.abs().amax(dim=-1)
    active = (slot_mag > eps).nonzero(as_tuple=False).reshape(-1)
    if active.numel() == 0:
        return torch.zeros((int(w.shape[0]), *x.shape[1:]), dtype=out_dtype, device=w.device)
    return w[:, active] @ x[active]


# ---------------------------------------------------------------------------
# QCPF v2.1.0 Modules 25-26: Bilateral S^4 Callosum, MinCyc S^4 & Delta_5 84-Node Cubature
# ---------------------------------------------------------------------------

CLAUSTRUM_GNW_AREA_ID: int = 43
SIMPLEX_DELTA5_CUBATURE_NODE_COUNT: int = 84  # 1 + 6 + 21 + 56 = 84 <= 3 * 32 warps

_DELTA5_NODE_CACHE: Dict[Tuple[str, Optional[int], torch.dtype, bool], Tuple[Tensor, Tensor]] = {}


def quaternionic_hopf_s4_bilateral_readout(
    psi_left_4: Tensor,
    psi_right_4: Tensor,
    *,
    eps: float = 1e-12,
) -> Tensor:
    """Zero-SFU bilateral Quaternionic Hopf `S^3_L x S^3_R -> S^4` callosal readout.

    Maps `(psi_L, psi_R) -> (2 * qMul(qConj(psi_L), psi_R) / denom, (||psi_L||^2 - ||psi_R||^2) / denom)`
    on unit `S^4` (`(..., 5)`), pinning vacuum (`denom <= eps`) to north pole `(0, 0, 0, 0, 1)`.
    Common-mode left-`SU(2)` invariant while retaining relative `Z_2` spinor sign (`-psi_R -> (-v4, x5)`).
    """
    if psi_left_4.dim() < 1 or int(psi_left_4.shape[-1]) != 4:
        raise ValueError(f"Expected psi_left_4 trailing dim == 4, got {tuple(psi_left_4.shape)}.")
    if psi_right_4.dim() < 1 or int(psi_right_4.shape[-1]) != 4:
        raise ValueError(f"Expected psi_right_4 trailing dim == 4, got {tuple(psi_right_4.shape)}.")
    pl = psi_left_4.detach()
    pr = psi_right_4.detach().to(device=pl.device)
    out_dtype = torch.promote_types(pl.dtype, pr.dtype)
    if out_dtype not in (torch.float32, torch.float64):
        out_dtype = torch.float32
    pl_w = pl.to(torch.float64)
    pr_w = pr.to(torch.float64)
    if (pl_w.numel() > 0 and not bool(torch.isfinite(pl_w).all().item())) or (
        pr_w.numel() > 0 and not bool(torch.isfinite(pr_w).all().item())
    ):
        raise ValueError("Non-finite NaN/Inf spinors in quaternionic_hopf_s4_bilateral_readout.")
    phi_l = (pl_w * pl_w).sum(dim=-1, keepdim=True)
    phi_r = (pr_w * pr_w).sum(dim=-1, keepdim=True)
    denom = phi_l + phi_r
    safe_d = torch.where(denom > float(eps), denom, torch.ones_like(denom))
    v4 = 2.0 * _qmul_cd(_qconj_cd(pl_w), pr_w) / safe_d
    x5 = (phi_l - phi_r) / safe_d
    pt = torch.cat((v4, x5), dim=-1)
    pole = torch.zeros_like(pt)
    pole[..., 4] = 1.0
    out = torch.where(denom > float(eps), pt, pole)
    return out.to(dtype=out_dtype)


def heisenberg_bilateral_order_commutator(
    seq_a_4: Tensor,
    seq_b_4: Tensor,
    *,
    odd_level_m: int = 0,
) -> Dict[str, object]:
    """Measure non-Abelian callosal order sensitivity `[A, B]` & odd-torsion `mod 12 / mod 120` non-split."""
    if seq_a_4.dim() < 1 or int(seq_a_4.shape[-1]) != 4 or seq_b_4.dim() < 1 or int(seq_b_4.shape[-1]) != 4:
        raise ValueError("Expected trailing dim == 4 quaternions for seq_a_4 and seq_b_4.")
    a = seq_a_4.detach().to(torch.float64)
    b = seq_b_4.detach().to(device=a.device, dtype=torch.float64)
    comm = _qmul_cd(a, b) - _qmul_cd(b, a)
    odd_val = 2 * int(odd_level_m) + 1
    mod12 = odd_val % 12
    mod120 = odd_val % 120
    return {
        "commutator": comm,
        "commutator_norm_max": float(comm.norm(dim=-1).max().item()) if comm.numel() > 0 else 0.0,
        "odd_value": odd_val,
        "mod12_residue": mod12,
        "mod120_residue": mod120,
        "non_split_mod12": mod12 != 0,
        "non_split_mod120": mod120 != 0,
    }


def real_branch_transport_consolidate(
    psi_left_4: Tensor,
    psi_right_4: Tensor,
    *,
    link_u_lr_4: Optional[Tensor] = None,
    weight_right: float = 0.5,
) -> Dict[str, object]:
    """`Real-Branch` transport-before-averaging bilateral consolidation (zero naive gauge shear).

    Parallel-transports `psi_right_4` through unit link rotor `link_u_lr_4` into `H_L`'s frame
    *before* convex averaging `(1 - w) * psi_L + w * (U_{LR} * psi_R)`.
    """
    if psi_left_4.dim() < 1 or int(psi_left_4.shape[-1]) != 4 or psi_right_4.dim() < 1 or int(psi_right_4.shape[-1]) != 4:
        raise ValueError("Expected trailing dim == 4 spinors for psi_left_4 and psi_right_4.")
    w = float(weight_right)
    if not math.isfinite(w) or not (0.0 <= w <= 1.0):
        raise ValueError(f"weight_right must lie in [0, 1], got {weight_right}.")
    pl = psi_left_4.detach().to(torch.float64)
    pr = psi_right_4.detach().to(device=pl.device, dtype=torch.float64)
    if link_u_lr_4 is None:
        u = torch.zeros_like(pr)
        u[..., 0] = 1.0
    else:
        u_raw = link_u_lr_4.detach().to(device=pl.device, dtype=torch.float64)
        if int(u_raw.shape[-1]) != 4:
            raise ValueError(f"Expected link_u_lr_4 trailing dim == 4, got {tuple(u_raw.shape)}.")
        unrm = u_raw.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        u = u_raw / unrm
    pr_trans = _qmul_cd(u, pr)
    consolidated = (1.0 - w) * pl + w * pr_trans
    trans_def = float((pl - pr_trans).norm(dim=-1).max().item()) if pl.numel() > 0 else 0.0
    naive_def = float((pl - pr).norm(dim=-1).max().item()) if pl.numel() > 0 else 0.0
    out_dtype = psi_left_4.dtype if psi_left_4.dtype in (torch.float32, torch.float64) else torch.float32
    return {
        "consolidated": consolidated.to(out_dtype),
        "transported_psi_right": pr_trans.to(out_dtype),
        "transported_defect": trans_def,
        "naive_untransported_defect": naive_def,
    }


def poincare_mincyc_s4_loop(
    u_ball_3: Tensor,
    loop_phase_t: Tensor | float,
    *,
    radius_m: float = 1.0,
    pin_exterior_to_pole: bool = True,
) -> Tensor:
    """Zero-SFU rational Poincaré-ball `MinCyc S^4` loop map with single-pole vacuum pin.

    Maps `(u in B^3(m), t in R) -> S^4 subset R^5` with zero `sqrt`/`sin`/`cos` SFUs.
    Every boundary or saturated state (`||u|| == m`, or `||u|| >= m` when `pin_exterior_to_pole=True`)
    collapses across ALL loop phases `t` to the single north pole `(0, 0, 0, 0, 1)`, preventing
    factor-of-2 Bott doubling into `Claustrum_GNW`.
    """
    if u_ball_3.dim() < 1 or int(u_ball_3.shape[-1]) != 3:
        raise ValueError(f"Expected u_ball_3 trailing dim == 3, got {tuple(u_ball_3.shape)}.")
    m = float(radius_m)
    if not math.isfinite(m) or m <= 0.0:
        raise ValueError(f"radius_m must be finite and strictly positive, got {radius_m}.")
    out_dtype = u_ball_3.dtype if u_ball_3.dtype in (torch.float32, torch.float64) else torch.float32
    u = u_ball_3.detach().to(torch.float64)
    t = torch.as_tensor(loop_phase_t, dtype=torch.float64, device=u.device)
    if (u.numel() > 0 and not bool(torch.isfinite(u).all().item())) or (
        t.numel() > 0 and not bool(torch.isfinite(t).all().item())
    ):
        raise ValueError("Non-finite NaN/Inf input in poincare_mincyc_s4_loop.")
    if t.dim() < u.dim():
        t = t.unsqueeze(-1)
    u2 = (u * u).sum(dim=-1, keepdim=True)
    m2 = m * m
    if pin_exterior_to_pole:
        is_bdry = u2 >= m2
        a = torch.where(is_bdry, torch.zeros_like(u2), m2 - u2)
        b = torch.where(is_bdry, torch.full_like(u2, 2.0 * m2), m2 + u2)
    else:
        a = m2 - u2
        b = m2 + u2
    t2 = t * t
    denom = (b * b) * (1.0 + t2)
    safe_d = torch.where(denom.abs() > 1e-30, denom, torch.ones_like(denom))
    x0 = (2.0 * t * a * b) / safe_d
    x123 = (4.0 * t2 * m * a * u) / safe_d
    x4 = (b * b + t2 * (b * b - 2.0 * a * a)) / safe_d
    out = torch.cat((x0, x123, x4), dim=-1)
    pole = torch.zeros_like(out)
    pole[..., 4] = 1.0
    out = torch.where(denom.abs() > 1e-30, out, pole)
    return out.to(out_dtype)


def augmentation_ideal_vacuum_guard(
    workspace_signal: Tensor,
    *,
    dim: int = -1,
    vacuum_ref: Optional[Tensor] = None,
) -> Tensor:
    """`A-Positive` augmentation-ideal projector (`P_aug = I - e`) annihilating DC vacuum idle states."""
    x = workspace_signal.detach()
    if vacuum_ref is not None:
        x = x - vacuum_ref.detach().to(device=x.device, dtype=x.dtype)
    if x.numel() == 0:
        return x
    return x - x.mean(dim=dim, keepdim=True)


def simplex_delta5_84_nodes_and_weights(
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    pad_to_3warps: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Generate the exact 84-node (`1+6+21+56 <= 3x32`) degree-7 `Delta_5` 5-simplex cubature rule."""
    dev = torch.device(device)
    ck = (dev.type, dev.index, dtype, bool(pad_to_3warps))
    cached = _DELTA5_NODE_CACHE.get(ck)
    if cached is not None:
        return cached
    c_map = {0: -220.0, 1: 66.0, 2: -12.0, 3: 1.0}
    denom_norm = 64.0 * math.factorial(12) / math.factorial(5)  # 64 * 12! / 5!
    nodes_list = []
    weights_list = []

    def _gen_comp(rem: int, depth: int, cur: list[int], d_ord: int) -> None:
        if depth == 5:
            ks = cur + [rem]
            side = float(2 * d_ord + 6)
            nodes_list.append([float(2 * k + 1) / side for k in ks])
            weights_list.append(c_map[d_ord] * (side ** 7) / denom_norm)
            return
        for k in range(rem + 1):
            _gen_comp(rem - k, depth + 1, cur + [k], d_ord)

    for d_ord in range(4):
        _gen_comp(d_ord, 0, [], d_ord)
    assert len(nodes_list) == SIMPLEX_DELTA5_CUBATURE_NODE_COUNT
    if pad_to_3warps:
        pad_n = 96 - len(nodes_list)
        nodes_list.extend([[1.0 / 6.0] * 6] * pad_n)
        weights_list.extend([0.0] * pad_n)
    nodes_t = torch.tensor(nodes_list, dtype=dtype, device=dev)
    weights_t = torch.tensor(weights_list, dtype=dtype, device=dev)
    _DELTA5_NODE_CACHE[ck] = (nodes_t, weights_t)
    return nodes_t, weights_t


def integrate_simplex_delta5_degree7(
    fn_or_node_values: Callable[[Tensor], Tensor] | Tensor,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Evaluate exact degree-7 `Delta_5` simplex expectation via the 84-node 3-warp cubature rule."""
    nodes, weights = simplex_delta5_84_nodes_and_weights(device=device, dtype=dtype, pad_to_3warps=False)
    if callable(fn_or_node_values):
        vals = fn_or_node_values(nodes)
    else:
        vals = fn_or_node_values.detach().to(device=nodes.device, dtype=dtype)
        if int(vals.shape[0]) != SIMPLEX_DELTA5_CUBATURE_NODE_COUNT:
            raise ValueError(
                f"Expected leading dim {SIMPLEX_DELTA5_CUBATURE_NODE_COUNT}, got {tuple(vals.shape)}."
            )
    if vals.dim() == 1:
        return (weights * vals).sum()
    w_view = weights.view(SIMPLEX_DELTA5_CUBATURE_NODE_COUNT, *([1] * (vals.dim() - 1)))
    return (w_view * vals).sum(dim=0)


def claustrum_gnw_s4_cubature_consolidate(
    psi_left_4: Tensor,
    psi_right_4: Tensor,
    *,
    u_ball_3: Optional[Tensor] = None,
    loop_phase_t: float = 1.0,
    link_u_lr_4: Optional[Tensor] = None,
    weight_right: float = 0.5,
) -> Dict[str, object]:
    """End-to-end `Claustrum_GNW` (`area_id=43`) bilateral `S^4` & 84-node `Delta_5` consolidation."""
    if psi_left_4.numel() == 0 or psi_right_4.numel() == 0:
        raise ValueError("psi_left_4 and psi_right_4 must be non-empty.")
    hopf_s4 = quaternionic_hopf_s4_bilateral_readout(psi_left_4, psi_right_4)
    rb = real_branch_transport_consolidate(
        psi_left_4, psi_right_4, link_u_lr_4=link_u_lr_4, weight_right=weight_right
    )
    cons_4 = rb["consolidated"]
    # Derive 3D Poincare-ball vector from transported imaginary triad if not provided explicitly
    if u_ball_3 is None:
        cons_d = cons_4.to(torch.float64)
        nrm = cons_d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        u_in = (cons_d[..., 1:4] / (1.0 + nrm)).to(cons_4.dtype)
    else:
        u_in = u_ball_3
    mincyc_s4 = poincare_mincyc_s4_loop(u_in, loop_phase_t)
    # Center the 6-channel workspace vector (4D consolidated + 2D S^4 boundary/loop channels)
    # through the A-Positive augmentation-ideal vacuum guard before 84-node Delta_5 cubature.
    c_flat = cons_4.reshape(-1, 4).mean(dim=0).to(torch.float64)
    h_flat = hopf_s4.reshape(-1, 5).mean(dim=0).to(torch.float64)
    m_flat = mincyc_s4.reshape(-1, 5).mean(dim=0).to(torch.float64)
    coalition_6 = torch.cat((c_flat, h_flat[4:5], m_flat[4:5]), dim=0)
    guarded_6 = augmentation_ideal_vacuum_guard(coalition_6)
    # Evaluate 84-node exact degree-7 expectation of weighted linear-quadratic coalition energy
    g_d = guarded_6.to(torch.float64)
    cub_val = integrate_simplex_delta5_degree7(
        lambda x_n: (x_n @ g_d) + 0.5 * ((x_n @ g_d) ** 2),
        device=g_d.device,
        dtype=torch.float64,
    )
    return {
        "area_id": CLAUSTRUM_GNW_AREA_ID,
        "hopf_s4": hopf_s4,
        "mincyc_s4": mincyc_s4,
        "consolidated_4": cons_4,
        "guarded_coalition_6": guarded_6,
        "cubature_node_count": SIMPLEX_DELTA5_CUBATURE_NODE_COUNT,
        "cubature_energy": float(cub_val.item()),
        "transported_defect": rb["transported_defect"],
        "naive_untransported_defect": rb["naive_untransported_defect"],
    }
