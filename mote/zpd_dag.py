# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Source-positive ZPD DAG anchoring & contractible parallel wave-front scheduler (QCPF v2.0.0).

Clean-room combinatorial graph invariants (no Mathlib, zero external code copied):
  - Enforces strict Tarjan SCC acyclicity via `tarjan_scc_and_toposort`.
  - Requires every node to be reachable from explicit root anchors (or `indeg == 0` sources),
    rejecting unanchored floating components / disconnected islands.
  - Emits strict graded wave-front layers `0 <= layer[u] < layer[v]` for every edge `u -> v`.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Sequence, Set, Tuple

from mote.zpd_curriculum import tarjan_scc_and_toposort


class ZPDUnanchoredComponentError(ValueError):
    """Raised when a ZPD DAG contains nodes unreachable from valid root source anchors."""


def validate_source_positive_dag_anchoring(
    node_ids: Sequence[str],
    hard_edges: Sequence[Tuple[str, str]],
    *,
    root_anchors: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Verify strict acyclicity, source-positive reachability & wave-front depth grading.

    Edge `(u, v)` means prerequisite `u` must precede `v`. Returns:
      - `anchors`: sorted root anchor IDs
      - `layers`: mapping `node_id -> wave-front depth >= 0` (`layers[u] < layers[v]`)
      - `wavefront_layers`: list of sorted node-ID lists grouped by depth
      - `ranks_u16`: deterministic Tarjan/Kahn `uint16` ranks
    """
    raw_nodes = [str(n) for n in node_ids]
    nodes = list(dict.fromkeys(raw_nodes))
    if len(nodes) != len(raw_nodes):
        raise ValueError("Duplicate node IDs detected in DAG node_ids.")
    edges = [(str(u), str(v)) for u, v in hard_edges]
    node_set: Set[str] = set(nodes)
    if not nodes:
        if edges:
            raise ValueError("Non-empty hard_edges supplied for empty node_ids.")
        if root_anchors:
            raise ValueError("Non-empty root_anchors supplied for empty node_ids.")
        return {"anchors": [], "layers": {}, "wavefront_layers": [], "ranks_u16": {}}

    ranks = tarjan_scc_and_toposort(nodes, edges)

    adj: Dict[str, List[str]] = {n: [] for n in nodes}
    indeg: Dict[str, int] = {n: 0 for n in nodes}
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1

    if root_anchors is None:
        anchors = sorted(n for n in nodes if indeg[n] == 0)
    else:
        anchors = sorted({str(a) for a in root_anchors})
        unknown = [a for a in anchors if a not in node_set]
        if unknown:
            raise ValueError(f"Unknown root_anchors: {unknown}")
        non_source = [a for a in anchors if indeg[a] > 0]
        if non_source:
            raise ZPDUnanchoredComponentError(
                f"Root anchors must have in-degree 0, got incoming edges on: {non_source}"
            )
    if not anchors:
        raise ZPDUnanchoredComponentError("DAG has zero source anchors (indeg == 0).")

    # BFS reachability from root anchors (prohibits floating components or unanchored roots!)
    reachable: Set[str] = set(anchors)
    q: deque[str] = deque(anchors)
    while q:
        cur = q.popleft()
        for nxt in adj[cur]:
            if nxt not in reachable:
                reachable.add(nxt)
                q.append(nxt)
    unanchored = sorted(node_set - reachable)
    if unanchored:
        raise ZPDUnanchoredComponentError(
            f"Unanchored floating nodes unreachable from root anchors {anchors}: {unanchored[:8]}"
        )

    # Unclamped O(V + E) Kahn topological order (avoids uint16 clamp inversions past 65,535 nodes!)
    indeg_work = indeg.copy()
    kahn_q: deque[str] = deque(sorted(n for n in nodes if indeg_work[n] == 0))
    layers: Dict[str, int] = {n: 0 for n in nodes}
    while kahn_q:
        u = kahn_q.popleft()
        du = layers[u]
        for v in adj[u]:
            if du + 1 > layers[v]:
                layers[v] = du + 1
            indeg_work[v] -= 1
            if indeg_work[v] == 0:
                kahn_q.append(v)

    max_layer = max(layers.values())
    wavefronts: List[List[str]] = [[] for _ in range(max_layer + 1)]
    for n in sorted(nodes):
        wavefronts[layers[n]].append(n)

    return {
        "anchors": anchors,
        "layers": layers,
        "wavefront_layers": wavefronts,
        "ranks_u16": ranks,
    }


# ---------------------------------------------------------------------------
# QCPF v2.1.0 Module 26: Feedback-Safe Weighted Termination Rank N = deg + 2*wt
# ---------------------------------------------------------------------------


class ZPDFeedbackRankError(ValueError):
    """Raised when a top-down context modulation feedback edge fails strict `N = deg + 2*wt` drop."""


def compute_feedback_termination_rank(deg: int, wt: int) -> int:
    """Compute weighted termination rank `N = deg + 2 * wt` for feedback-safe modulation loops."""
    d, w = int(deg), int(wt)
    if d < 0 or w < 0:
        raise ValueError(f"deg and wt must be non-negative integers, got deg={d}, wt={w}.")
    return d + 2 * w


def validate_feedback_safe_weighted_rank(
    node_ids: Sequence[str],
    hard_edges: Sequence[Tuple[str, str]],
    feedback_edges: Sequence[Tuple[str, str] | Tuple[str, str, int, int]],
    *,
    root_anchors: Optional[Sequence[str]] = None,
    initial_weight: int = 4,
) -> Dict[str, object]:
    """Verify source-positive feedforward spine + strictly decreasing `N = deg + 2*wt` feedback edges.

    Each feedback edge is either `(src, dst)` (default `delta_deg = +1, delta_wt = -1 -> delta_rank = -1`)
    or `(src, dst, delta_deg, delta_wt)`. Every feedback modulation edge MUST consume positive jet weight
    (`delta_wt <= -1`) and strictly lower `N = deg + 2 * wt` (`delta_deg + 2 * delta_wt <= -1`),
    guaranteeing finite loop termination even under top-down context modulation.
    """
    init_w = int(initial_weight)
    if init_w < 0:
        raise ValueError(f"initial_weight must be non-negative, got {initial_weight}.")
    base = validate_source_positive_dag_anchoring(node_ids, hard_edges, root_anchors=root_anchors)
    node_set: Set[str] = {str(n) for n in node_ids}
    layers: Dict[str, int] = base["layers"]  # type: ignore[assignment]
    init_ranks = {n: compute_feedback_termination_rank(layers[n], init_w) for n in sorted(node_set)}

    edge_deltas: List[Dict[str, object]] = []
    for edge in feedback_edges:
        if len(edge) == 2:
            src, dst = str(edge[0]), str(edge[1])
            d_deg, d_wt = 1, -1
        elif len(edge) == 4:
            src, dst = str(edge[0]), str(edge[1])
            d_deg, d_wt = int(edge[2]), int(edge[3])
        else:
            raise ValueError(f"Feedback edge must be a 2-tuple or 4-tuple, got {edge!r}.")
        if src not in node_set or dst not in node_set:
            raise ValueError(f"Unknown feedback edge endpoint: ({src!r}, {dst!r}).")
        d_rank = d_deg + 2 * d_wt
        if d_wt > -1:
            raise ZPDFeedbackRankError(
                f"Feedback edge ({src!r} -> {dst!r}) does not consume weight (delta_wt={d_wt} > -1)."
            )
        if d_rank >= 0:
            raise ZPDFeedbackRankError(
                f"Feedback edge ({src!r} -> {dst!r}) fails strict N = deg + 2*wt decrease "
                f"(delta_deg={d_deg}, delta_wt={d_wt}, delta_rank={d_rank} >= 0)."
            )
        edge_deltas.append(
            {
                "src": src,
                "dst": dst,
                "delta_deg": d_deg,
                "delta_wt": d_wt,
                "delta_rank": d_rank,
            }
        )

    out = dict(base)
    out.update(
        {
            "initial_weight": init_w,
            "initial_ranks": init_ranks,
            "feedback_edge_deltas": edge_deltas,
            "max_feedback_steps": init_w,
            "feedback_safe": True,
        }
    )
    return out
