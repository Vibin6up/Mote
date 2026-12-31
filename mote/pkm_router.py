# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""3-way Product-Key (PKM) Thalamic Router (1.07B Motes in 252 KiB L2) & 2,560 B Quiescent codec."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor

from mote.column_spec import MOTE_QUIESCENT_BYTES

# 128 B quiescent header layout:
#   [0:16]  8 x float16 per-warp NF4 scales
#   [16:18] float16 w_out_scale_fp16
#   [18:20] float16 omega_mean_fp16
#   [20:24] uint32 area_id
#   [24:25] uint8 archetype
#   [25:29] uint32 generation
#   [29:128] reserved (zero)
_HDR_STRUCT = struct.Struct("<8HHHIBI")


@dataclass(frozen=True)
class MoteQuiescentMeta:
    scales_fp16: Tuple[float, ...]
    w_out_scale_fp16: float
    omega_mean_fp16: float
    area_id: int
    archetype: int
    generation: int


def pack_mote_header_128b(
    *,
    scales_fp16: Tensor,
    w_out_scale_fp16: float,
    omega_mean: float,
    area_id: int,
    archetype: int,
    generation: int,
) -> bytes:
    """Pack exact 128 B quiescent header preserving all scales and structural metadata."""
    sc_u16 = scales_fp16.detach().cpu().to(torch.float16).reshape(8).view(torch.uint16).tolist()
    wo_u16 = int(torch.tensor(float(w_out_scale_fp16), dtype=torch.float16).view(torch.uint16).item())
    om_u16 = int(torch.tensor(float(omega_mean), dtype=torch.float16).view(torch.uint16).item())
    packed = _HDR_STRUCT.pack(
        *sc_u16, wo_u16, om_u16, int(area_id) & 0xFFFFFFFF, int(archetype) & 0xFF, int(generation) & 0xFFFFFFFF
    )
    return packed + (b"\x00" * (128 - len(packed)))


def unpack_mote_header_128b(hdr: bytes) -> MoteQuiescentMeta:
    """Unpack a 128 B quiescent header back into structured Mote metadata."""
    if len(hdr) != 128:
        raise ValueError(f"Expected 128 B header, got {len(hdr)} B.")
    vals = _HDR_STRUCT.unpack_from(hdr, 0)
    sc_t = torch.tensor(vals[:8], dtype=torch.uint16).view(torch.float16).float().tolist()
    wo = float(torch.tensor(vals[8], dtype=torch.uint16).view(torch.float16).item())
    om = float(torch.tensor(vals[9], dtype=torch.uint16).view(torch.float16).item())
    return MoteQuiescentMeta(
        scales_fp16=tuple(sc_t),
        w_out_scale_fp16=wo,
        omega_mean_fp16=om,
        area_id=int(vals[10]),
        archetype=int(vals[11]),
        generation=int(vals[12]),
    )


@dataclass(frozen=True)
class RoutingDecision:
    vram_hit_ids: Tensor
    prefetch_miss_ids: Tensor
    selected_bucket_ids: Tensor
    quota_counts: Dict[str, int]


def compute_astra_future_obligation_debt(
    probs: Tensor | Sequence[float],
    *,
    tie2: Optional[bool] = None,
    tie_tol: float = 1e-3,
) -> float:
    """Zero-SFU Astra future-obligation epistemic debt potential V(q_eff, m).

    V(q_eff, m) = 1.5 * (1 - sum_i p_i^2) + 0.21 * 1_{m=2}
    Equals 0.0 on pure resolved states [1, 0, 0], rises strictly with Gini/Tsallis-2
    impurity across unresolved compatible futures, and equals 0.96 on a binary tie.
    """
    if isinstance(probs, Tensor):
        vals = [max(0.0, float(v)) for v in probs.detach().reshape(-1).to(dtype=torch.float64).tolist()]
    else:
        vals = [max(0.0, float(v)) for v in probs]
    if not vals:
        return 0.0
    total = sum(vals)
    normed = [v / total for v in vals] if total > 0.0 else [0.0 for _ in vals]
    sum_sq = sum(v * v for v in normed)
    if tie2 is None:
        s_vals = sorted(normed, reverse=True)
        tol = float(tie_tol)
        is_tie2 = (
            len(s_vals) >= 2
            and s_vals[1] > tol
            and abs(s_vals[0] - s_vals[1]) <= tol
            and (len(s_vals) < 3 or (s_vals[1] - s_vals[2]) > tol)
        )
    else:
        is_tie2 = bool(tie2)
    return float(1.5 * (1.0 - sum_sq) + (0.21 if is_tie2 else 0.0))


class ProductKeyThalamicRouter:
    """Sub-linear 3-way Product-Key Memory Thalamic Router (`1,024^3 = 1,073,741,824` cells)."""

    def __init__(
        self,
        codebooks_fp16: Optional[Tensor] = None,
        *,
        device: torch.device | str = "cuda:0",
        seed: int = 1337,
        max_prefetch_per_tick: int = 16,
        quotas: Tuple[Tuple[str, int], ...] = (
            ("a1_mgn_hearing", 32),
            ("v1_it_sc_vision", 48),
            ("diva_crus_vocal", 24),
            ("open_association_dmn", 152),
        ),
    ) -> None:
        self.device = torch.device(device)
        self.quotas = quotas
        self.max_prefetch_per_tick = int(max_prefetch_per_tick)
        if sum(q for _, q in quotas) != 256:
            raise ValueError("TRN floor quotas must sum to exactly 256.")

        if codebooks_fp16 is not None:
            if tuple(codebooks_fp16.shape) != (3, 1024, 42):
                raise ValueError(f"Expected (3, 1024, 42), got {tuple(codebooks_fp16.shape)}.")
            self.codebooks = codebooks_fp16
        else:
            gen = torch.Generator(device="cpu").manual_seed(seed)
            raw = torch.randn((3, 1024, 42), generator=gen, dtype=torch.float32)
            raw = raw / raw.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            self.codebooks = raw.to(device=self.device, dtype=torch.float16)

        self._postings: Dict[int, List[int]] = {}
        self._col_bucket: Dict[int, int] = {}
        self._col_subsystem: Dict[int, str] = {}
        self._vram_resident: Set[int] = set()
        self._vram_resident_list: List[int] = []
        self._sub_resident: Dict[str, Set[int]] = {name: set() for name, _ in quotas}
        self._sub_resident_list: Dict[str, List[int]] = {name: [] for name, _ in quotas}
        self._rr_global_cursor: int = 0
        self._rr_sub_cursor: Dict[str, int] = {name: 0 for name, _ in quotas}
        self._last_top_probs: Optional[Tensor] = None

    @property
    def addressable_cells(self) -> int:
        return 1024 ** 3

    @property
    def codebook_nbytes(self) -> int:
        return int(self.codebooks.numel() * self.codebooks.element_size())

    def register_column(
        self,
        col_id: int,
        key_126: Tensor,
        *,
        subsystem: str = "open_association_dmn",
        vram_resident: bool = True,
    ) -> int:
        """Assign or re-assign a column to its nearest product cell without leaking stale postings."""
        cid = int(col_id)
        if cid in self._col_bucket:
            old_b = self._col_bucket[cid]
            lst = self._postings.get(old_b)
            if lst and cid in lst:
                lst.remove(cid)
                if not lst:
                    self._postings.pop(old_b, None)
            old_sub = self._col_subsystem.get(cid)
            if old_sub in self._sub_resident and cid in self._sub_resident[old_sub]:
                self._sub_resident[old_sub].discard(cid)
                sub_l = self._sub_resident_list.get(old_sub)
                if sub_l and cid in sub_l:
                    sub_l.remove(cid)

        q = key_126.detach().to(device=self.device, dtype=torch.float32).reshape(3, 42, 1)
        scores = torch.bmm(self.codebooks.float(), q).squeeze(-1)  # (3, 1024)
        c0, c1, c2 = scores.argmax(dim=-1).cpu().tolist()
        bucket = (int(c0) << 20) | (int(c1) << 10) | int(c2)
        self._postings.setdefault(bucket, []).append(cid)
        self._col_bucket[cid] = bucket
        self._col_subsystem[cid] = subsystem
        self._sub_resident.setdefault(subsystem, set())
        self._sub_resident_list.setdefault(subsystem, [])
        self._rr_sub_cursor.setdefault(subsystem, 0)
        if vram_resident:
            if cid not in self._vram_resident:
                self._vram_resident.add(cid)
                self._vram_resident_list.append(cid)
            if cid not in self._sub_resident[subsystem]:
                self._sub_resident[subsystem].add(cid)
                self._sub_resident_list[subsystem].append(cid)
        else:
            self.set_residency(cid, False)
        return bucket

    def update_column_subsystem(self, col_id: int, new_subsystem: str) -> None:
        """Re-assign a column's TRN floor-quota subsystem without losing bucket postings."""
        cid = int(col_id)
        old_sub = self._col_subsystem.get(cid)
        if old_sub == new_subsystem:
            return
        is_res = cid in self._vram_resident
        if old_sub is not None and old_sub in self._sub_resident:
            self._sub_resident[old_sub].discard(cid)
            sub_l = self._sub_resident_list.get(old_sub)
            if sub_l and cid in sub_l:
                sub_l.remove(cid)
        self._col_subsystem[cid] = new_subsystem
        self._sub_resident.setdefault(new_subsystem, set())
        self._sub_resident_list.setdefault(new_subsystem, [])
        self._rr_sub_cursor.setdefault(new_subsystem, 0)
        if is_res and cid not in self._sub_resident[new_subsystem]:
            self._sub_resident[new_subsystem].add(cid)
            self._sub_resident_list[new_subsystem].append(cid)

    def rebuild_resident_lists(self) -> None:
        """Rebuild ordered round-robin resident lists after checkpoint restore."""
        self._vram_resident_list = sorted(self._vram_resident)
        self._sub_resident_list = {name: [] for name, _ in self.quotas}
        for cid in self._vram_resident_list:
            sub = self._col_subsystem.get(cid, "open_association_dmn")
            self._sub_resident_list.setdefault(sub, []).append(cid)
            self._rr_sub_cursor.setdefault(sub, 0)

    def set_residency(self, col_id: int, vram_resident: bool) -> None:
        cid = int(col_id)
        sub = self._col_subsystem.get(cid)
        if vram_resident:
            if cid not in self._vram_resident:
                self._vram_resident.add(cid)
                self._vram_resident_list.append(cid)
            if sub is not None:
                self._sub_resident.setdefault(sub, set())
                self._sub_resident_list.setdefault(sub, [])
                if cid not in self._sub_resident[sub]:
                    self._sub_resident[sub].add(cid)
                    self._sub_resident_list[sub].append(cid)
        else:
            if cid in self._vram_resident:
                self._vram_resident.discard(cid)
                if cid in self._vram_resident_list:
                    self._vram_resident_list.remove(cid)
            if sub is not None and sub in self._sub_resident:
                self._sub_resident[sub].discard(cid)
                sub_l = self._sub_resident_list.get(sub)
                if sub_l and cid in sub_l:
                    sub_l.remove(cid)

    def _compute_beam_buckets_and_scores(
        self,
        query_126: Tensor,
        beam: int,
    ) -> Tuple[List[int], Tensor]:
        """Single batched bmm + single CPU transfer (zero per-element .item() syncs)."""
        q = query_126.detach().to(device=self.device, dtype=torch.float32).reshape(3, 42, 1)
        scores = torch.bmm(self.codebooks.float(), q).squeeze(-1)  # (3, 1024)
        b_eff = min(int(beam), int(scores.shape[1]))
        vals, idxs = torch.topk(scores, b_eff, dim=-1)  # (3, B)
        tot = vals[0][:, None, None] + vals[1][None, :, None] + vals[2][None, None, :]
        buckets_3d = (
            (idxs[0][:, None, None] << 20)
            | (idxs[1][None, :, None] << 10)
            | idxs[2][None, None, :]
        )
        k_top = min(b_eff * b_eff, tot.numel())
        top_vals, flat_idx = torch.topk(tot.reshape(-1), k_top)
        b_sel = buckets_3d.reshape(-1)[flat_idx].detach().cpu().tolist()
        return [int(b) for b in b_sel], top_vals[: min(8, top_vals.numel())].detach().cpu().float()

    def _route_from_beam(
        self,
        b_list: List[int],
        *,
        k_active: int,
    ) -> RoutingDecision:
        candidates: List[int] = []
        seen: Set[int] = set()
        for bucket in b_list:
            for cid in self._postings.get(bucket, ()):
                if cid not in seen:
                    seen.add(cid)
                    candidates.append(cid)

        # Scale floor quotas proportionally if caller requests k_active < 256
        scale = min(1.0, k_active / 256.0)
        floor_targets: Dict[str, int] = {name: int(q_n * scale) for name, q_n in self.quotas}

        vram_hits: List[int] = []
        misses: List[int] = []
        picked: Set[int] = set()
        quota_counts: Dict[str, int] = {name: 0 for name, _ in self.quotas}

        def _add_hit(cid: int, sub: str) -> None:
            if cid in picked or len(vram_hits) >= k_active:
                return
            picked.add(cid)
            vram_hits.append(cid)
            quota_counts[sub] = quota_counts.get(sub, 0) + 1

        def _add_miss(cid: int) -> None:
            if cid in picked or len(misses) >= self.max_prefetch_per_tick:
                return
            picked.add(cid)
            misses.append(cid)

        # Pass 1: Beam-matched candidates respecting floor quotas first
        for cid in candidates:
            sub = self._col_subsystem.get(cid, "open_association_dmn")
            if cid in self._vram_resident:
                if quota_counts.get(sub, 0) < floor_targets.get(sub, 0):
                    _add_hit(cid, sub)
            else:
                _add_miss(cid)

        # Pass 2: Fair round-robin backfill for remaining reserved floor quotas
        for sub, target in floor_targets.items():
            if quota_counts.get(sub, 0) >= target or len(vram_hits) >= k_active:
                continue
            rlist = self._sub_resident_list.get(sub, [])
            if not rlist:
                continue
            n_r = len(rlist)
            cur = self._rr_sub_cursor.get(sub, 0) % n_r
            scanned = 0
            while scanned < n_r and quota_counts.get(sub, 0) < target and len(vram_hits) < k_active:
                cid = rlist[(cur + scanned) % n_r]
                scanned += 1
                if cid not in picked:
                    _add_hit(cid, sub)
            self._rr_sub_cursor[sub] = (cur + scanned) % n_r

        # Pass 3: Open fill from remaining beam candidates
        for cid in candidates:
            if len(vram_hits) >= k_active:
                break
            if cid in self._vram_resident and cid not in picked:
                _add_hit(cid, self._col_subsystem.get(cid, "open_association_dmn"))

        # Pass 4: Fair global round-robin backfill across ALL VRAM-resident columns (zero starvation!)
        if len(vram_hits) < k_active and self._vram_resident_list:
            glist = self._vram_resident_list
            n_g = len(glist)
            cur_g = self._rr_global_cursor % n_g
            scanned_g = 0
            while scanned_g < n_g and len(vram_hits) < k_active:
                cid = glist[(cur_g + scanned_g) % n_g]
                scanned_g += 1
                if cid not in picked:
                    _add_hit(cid, self._col_subsystem.get(cid, "open_association_dmn"))
            self._rr_global_cursor = (cur_g + scanned_g) % n_g

        return RoutingDecision(
            vram_hit_ids=torch.tensor(vram_hits, dtype=torch.int32, device=self.device),
            prefetch_miss_ids=torch.tensor(misses, dtype=torch.int32, device=self.device),
            selected_bucket_ids=torch.tensor(b_list, dtype=torch.int64, device=self.device),
            quota_counts=quota_counts,
        )

    def route_query(
        self,
        query_126: Tensor,
        *,
        k_active: int = 256,
        beam: int = 8,
    ) -> RoutingDecision:
        """Guarantee reserved TRN floor quotas first, then fill open slots up to k_active."""
        b_list, _ = self._compute_beam_buckets_and_scores(query_126, beam)
        return self._route_from_beam(b_list, k_active=k_active)

    def route_query_with_debt(
        self,
        query_126: Tensor,
        *,
        k_active: int = 256,
        beam: int = 8,
        temp: float = 0.5,
    ) -> Tuple[RoutingDecision, float]:
        """Single-matmul routing + zero-SFU squared-margin Born Astra epistemic debt V."""
        b_list, top_scores = self._compute_beam_buckets_and_scores(query_126, beam)
        # Zero-SFU algebraic Born distribution (replaces exp softmax SFU)
        s_shift = (top_scores - top_scores.min()) / max(1e-4, float(temp))
        weights = (s_shift + 1e-3) * (s_shift + 1e-3)
        probs = weights / weights.sum().clamp_min(1e-12)
        self._last_top_probs = probs
        debt_v = compute_astra_future_obligation_debt(probs)
        return self._route_from_beam(b_list, k_active=k_active), debt_v


def deflate_mote_to_quiescent_2560b(
    psi_256x4: Tensor,
    header_128b: Tensor | bytes,
    nf4_1408b: Tensor,
) -> bytes:
    """Pack an active Mote into the exact 2,560 B (10.0 B/n) quiescent hibernation struct."""
    psi_q = torch.clamp((psi_256x4.detach().float().cpu().reshape(1024) * 127.0).round(), -127, 127).to(torch.int8)
    if isinstance(header_128b, (bytes, bytearray)):
        hdr_bytes = bytes(header_128b)
    else:
        hdr_bytes = header_128b.detach().cpu().to(torch.uint8).reshape(128).numpy().tobytes()
    if len(hdr_bytes) != 128:
        raise ValueError(f"Expected 128 B header, got {len(hdr_bytes)} B.")
    nf4 = nf4_1408b.detach().cpu().to(torch.uint8).reshape(1408)
    blob = psi_q.numpy().tobytes() + hdr_bytes + nf4.numpy().tobytes()
    if len(blob) != MOTE_QUIESCENT_BYTES:
        raise ValueError(f"Expected {MOTE_QUIESCENT_BYTES} B, got {len(blob)} B.")
    return blob


def inflate_quiescent_2560b_psi(blob: bytes, device: torch.device | str = "cpu") -> Tuple[Tensor, Tensor, Tensor]:
    """Unpack a 2,560 B quiescent Mote blob back into (psi_256x4 float32, header_128b, nf4_1408b)."""
    if len(blob) != MOTE_QUIESCENT_BYTES:
        raise ValueError(f"Expected {MOTE_QUIESCENT_BYTES} B, got {len(blob)} B.")
    raw = torch.frombuffer(bytearray(blob), dtype=torch.uint8)
    psi_i8 = raw[:1024].view(torch.int8).float() * (1.0 / 127.0)
    hdr = raw[1024:1152].clone()
    nf4 = raw[1152:2560].clone()
    return psi_i8.reshape(256, 4).to(device), hdr.to(device), nf4.to(device)


# ---------------------------------------------------------------------------
# QCPF v2.0.0 Module 24: 2D Hypergrid t1+t2-1 Anchor Skeleton & 3D Pairwise
# ---------------------------------------------------------------------------


def _hg_qmul(a: Tensor, b: Tensor) -> Tensor:
    aw, ax, ay, az = a.unbind(dim=-1)
    bw, bx, by, bz = b.unbind(dim=-1)
    return torch.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        dim=-1,
    )


def _hg_qconj(q: Tensor) -> Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


class Hypergrid2DAnchorSkeleton:
    """2D Hypergrid `V_2`-free spanning-tree canonical L-chain (`canonChain2`) anchor table.

    Stores ONLY `t1 + t2 - 1` anchor entries (`(x, 0)` for `x in [0, t1)` and `(t1 - 1, y)`
    for `y in [0, t2)` sharing pivot `(t1 - 1, 0)`):
      - `[8]x[8]`:     `15` vs `64`     (`4.27x` compression)
      - `[64]x[64]`:   `127` vs `4,096` (`32.25x` compression)
      - `[256]x[256]`: `511` vs `65,536` (`128.25x` compression)
    Recovers any `(x, y)` in uniform **depth 2** (exact additive log-gain or flat `SU(2)` rotor).
    """

    def __init__(self, row_col0: Tensor, rowlast_col: Tensor) -> None:
        if row_col0.shape[0] <= 0 or rowlast_col.shape[0] <= 0:
            raise ValueError("Hypergrid dimensions t1, t2 must be positive.")
        if tuple(row_col0.shape[1:]) != tuple(rowlast_col.shape[1:]):
            raise ValueError(
                f"Anchor feature shapes mismatch: {tuple(row_col0.shape[1:])} vs {tuple(rowlast_col.shape[1:])}."
            )
        self.t1 = int(row_col0.shape[0])
        self.t2 = int(rowlast_col.shape[0])
        self.row_col0 = row_col0.clone()
        self.rowlast_col = rowlast_col.clone()
        # Keep pivot consistent at (t1 - 1, 0)
        self.rowlast_col[0].copy_(self.row_col0[self.t1 - 1])

    @classmethod
    def from_full_grid(cls, grid_t1_t2: Tensor) -> "Hypergrid2DAnchorSkeleton":
        t1 = int(grid_t1_t2.shape[0])
        return cls(grid_t1_t2[:, 0], grid_t1_t2[t1 - 1, :])

    @property
    def anchor_count(self) -> int:
        return self.t1 + self.t2 - 1

    @property
    def full_grid_count(self) -> int:
        return self.t1 * self.t2

    @property
    def compression_ratio(self) -> float:
        return float(self.full_grid_count) / float(self.anchor_count)

    @staticmethod
    def bipartite_forest_saturation_limit(t1: int, t2: int) -> int:
        a, b = int(t1), int(t2)
        return 0 if (a <= 0 or b <= 0) else a + b - 1

    @staticmethod
    def has_induced_v2_poset(cells: Sequence[Tuple[int, int]]) -> bool:
        """Exact induced `V_2` fork detector (`a < b`, `a < c`, `b || c` in 2D product poset)."""
        n = len(cells)
        for i in range(n):
            x0, y0 = cells[i]
            for j in range(n):
                if j == i:
                    continue
                x1, y1 = cells[j]
                if not (x0 <= x1 and y0 <= y1 and (x0 < x1 or y0 < y1)):
                    continue
                for k in range(j + 1, n):
                    if k == i:
                        continue
                    x2, y2 = cells[k]
                    if not (x0 <= x2 and y0 <= y2 and (x0 < x2 or y0 < y2)):
                        continue
                    if not ((x1 <= x2 and y1 <= y2) or (x2 <= x1 and y2 <= y1)):
                        return True
        return False

    def _check_idx(self, x_idx: int, y_idx: int) -> Tuple[int, int]:
        xi, yi = int(x_idx), int(y_idx)
        if not (0 <= xi < self.t1 and 0 <= yi < self.t2):
            raise IndexError(f"Hypergrid index ({xi}, {yi}) out of range [0, {self.t1}) x [0, {self.t2}).")
        return xi, yi

    def recover_additive(self, x_idx: int, y_idx: int) -> Tensor:
        """Depth-2 additive cross-ratio recovery `M(x, 0) + M(t1-1, y) - M(t1-1, 0)`."""
        xi, yi = self._check_idx(x_idx, y_idx)
        return self.row_col0[xi] + self.rowlast_col[yi] - self.row_col0[self.t1 - 1]

    def recover_full_grid(self) -> Tensor:
        pivot = self.row_col0[self.t1 - 1]
        a = self.row_col0.unsqueeze(1)
        b = self.rowlast_col.unsqueeze(0)
        return a + b - pivot

    def recover_su2_rotor(self, x_idx: int, y_idx: int) -> Tensor:
        """Depth-2 non-Abelian `SU(2)` flat-gauge recovery `g_x * g_last^* * h_y / ||g_last||^2`."""
        xi, yi = self._check_idx(x_idx, y_idx)
        if int(self.row_col0.shape[-1]) != 4:
            raise ValueError(f"recover_su2_rotor requires trailing dim 4, got {tuple(self.row_col0.shape)}.")
        gx = self.row_col0[xi].to(torch.float64)
        gl = self.row_col0[self.t1 - 1].to(torch.float64)
        hy = self.rowlast_col[yi].to(torch.float64)
        nsq = (gl * gl).sum(dim=-1, keepdim=True)
        if bool((nsq <= 1e-12).any().item()):
            raise ValueError("Degenerate zero-norm SU(2) pivot in Hypergrid2DAnchorSkeleton.")
        return _hg_qmul(gx, _hg_qmul(_hg_qconj(gl), hy)) / nsq

    def detect_v2_novelty(
        self,
        x_idx: int,
        y_idx: int,
        observed_val: Tensor | float,
        *,
        threshold: float = 0.15,
    ) -> Dict[str, object]:
        """Flag non-factorizable `V_2` novelty whenever observation diverges from depth-2 skeleton."""
        pred = self.recover_additive(x_idx, y_idx)
        p_dt = torch.float64 if pred.dtype == torch.float64 else torch.float32
        obs = torch.as_tensor(observed_val, dtype=p_dt, device=pred.device)
        if tuple(obs.shape) != tuple(pred.shape):
            raise ValueError(f"observed_val shape {tuple(obs.shape)} != predicted shape {tuple(pred.shape)}.")
        if not bool(torch.isfinite(obs).all().item()):
            return {"is_novel_v2": True, "residual": float("inf"), "threshold": float(threshold), "predicted": pred}
        residual = float((obs - pred.to(p_dt)).norm().item())
        return {
            "is_novel_v2": residual > float(threshold),
            "residual": residual,
            "threshold": float(threshold),
            "predicted": pred,
        }


class Hypergrid3DPairwiseAnchorRouter:
    """Factor 3D `[K] x [K] x [K]` PKM anchor calibration pairwise into two 2D skeletons."""

    def __init__(self, skel_01: Hypergrid2DAnchorSkeleton, skel_12: Hypergrid2DAnchorSkeleton) -> None:
        if skel_01.t2 != skel_12.t1:
            raise ValueError(f"Shared axis mismatch: skel_01.t2={skel_01.t2} != skel_12.t1={skel_12.t1}.")
        self.skel_01 = skel_01
        self.skel_12 = skel_12

    @classmethod
    def from_full_volume(cls, vol_t1_t2_t3: Tensor) -> "Hypergrid3DPairwiseAnchorRouter":
        """Build consistent pairwise 2D skeletons from slices `M[:, :, 0]` and `M[-1, :, :]`."""
        skel_01 = Hypergrid2DAnchorSkeleton.from_full_grid(vol_t1_t2_t3[:, :, 0])
        skel_12 = Hypergrid2DAnchorSkeleton.from_full_grid(vol_t1_t2_t3[-1, :, :])
        return cls(skel_01, skel_12)

    @property
    def anchor_count(self) -> int:
        return self.skel_01.anchor_count + self.skel_12.anchor_count

    @property
    def full_volume_count(self) -> int:
        return self.skel_01.t1 * self.skel_01.t2 * self.skel_12.t2

    @property
    def compression_ratio(self) -> float:
        return float(self.full_volume_count) / float(self.anchor_count)

    def recover_pairwise(self, i0: int, i1: int, i2: int) -> Tensor:
        """Cancellation-free depth-3 pairwise recovery `A_01(i0, i1) + (A_12(t1-1, i2) - A_12(t1-1, 0))`."""
        k1 = self.skel_12.t1 - 1
        i2_c = int(i2)
        if not (0 <= i2_c < self.skel_12.t2):
            raise IndexError(f"Hypergrid z index {i2_c} out of range [0, {self.skel_12.t2}).")
        return self.skel_01.recover_additive(i0, i1) + (
            self.skel_12.rowlast_col[i2_c] - self.skel_12.row_col0[k1]
        )
