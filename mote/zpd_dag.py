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
