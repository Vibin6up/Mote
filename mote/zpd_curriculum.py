# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Universal multi-tier ZPD DAG cartridge compiler, Tarjan SCC gate & license CI denylist.

Zero copyrighted data blobs vendored into git. Supports:
  - 21 Tier-A permissive schema specs (`Apache-2.0`, `MIT`, `BSD-*`, `CC0-1.0`, `CC-BY-4.0`)
  - 5 SHA-256-pinned external read-only Tier-B share-alike cartridge mounts (NEVER vendored)
  - Hard CI license & restricted-dataset denylist (`CC-BY-NC*`, `GPL*`, `NOASSERTION`, etc.)
  - Iterative Tarjan SCC strict acyclicity gate (`|SCC| == 1`, zero self-loops, `uint16` ranks)
  - Vygotsky ZPD frontier scheduler prioritized by Mote Dual-EMA Learning Progress `LP_m`
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from mote.callosum import EpistemicQuestion


class LicensePolicyViolationError(ValueError):
    """Raised when a cartridge violates the SPDX allowlist, denylist, or vendoring rule."""


class ZPDCycleError(ValueError):
    """Raised when a ZPD curriculum graph contains a cycle or self-loop."""


ALLOWED_TIER_A_LICENSES: frozenset[str] = frozenset(
    {
        "Apache-2.0",
        "MIT",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC0-1.0",
        "CC-BY-4.0",
    }
)

ALLOWED_TIER_B_LICENSES: frozenset[str] = frozenset(
    {
        "ODbL-1.0",
        "CC-BY-SA-4.0",
        "CC-BY-SA-3.0",
    }
)

DENYLIST_LICENSE_PATTERNS: Tuple[str, ...] = (
    r"^$",
    r"CC-BY-NC",
    r"(?<![A-Z])GPL",
    r"LGPL",
    r"AGPL",
    r"SSPL",
    r"NOASSERTION",
    r"^NONE$",
    r"PROPRIETARY",
    r"UNKNOWN",
)

DENYLIST_SOURCE_SUBSTRINGS: Tuple[str, ...] = (
    "junyi",
    "assistments",
    "khan content",
    "khan academy",
    "khanacademy",
    "mooccubex",
    "al cpl",
    "lecturebank",
    "usaco guide",
    "usacoguide",
    "developer roadmap",
    "k12 kgraph",
    "cn k12 math knowledge graph",
    "morpholex",
    "norare",
    "openscied k 5",
    "openscied k5",
    "openscied 9 12",
    "openscied 912",
    "wordbankr",
)

_REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class CartridgeSchemaSpec:
    schema_id: str
    name: str
    tier: str  # "A" or "B"
    spdx_license: str
    allowed_subdirs: Tuple[str, ...] = ()
    forbidden_subdirs: Tuple[str, ...] = ()
    requires_external_mount: bool = False
    notes: str = ""


# 21 Tier-A permissive clean-room schema specifications (zero data blobs vendored in git!)
TIER_A_CARTRIDGE_SCHEMAS: Dict[str, CartridgeSchemaSpec] = {
    "cdc_milestones": CartridgeSchemaSpec("cdc_milestones", "CDC Developmental Milestones", "A", "CC0-1.0"),
    "who_gsed_dscore": CartridgeSchemaSpec("who_gsed_dscore", "WHO GSED / D-score", "A", "CC-BY-4.0"),
    "stanford_wordbank_csv": CartridgeSchemaSpec("stanford_wordbank_csv", "Stanford Wordbank CSV (no GPL R wrapper)", "A", "CC-BY-4.0", forbidden_subdirs=("wordbankr",)),
    "cmudict": CartridgeSchemaSpec("cmudict", "CMU Pronouncing Dictionary", "A", "BSD-2-Clause"),
    "open_english_wordnet": CartridgeSchemaSpec("open_english_wordnet", "Open English WordNet", "A", "CC-BY-4.0"),
    "babyai_minigrid": CartridgeSchemaSpec("babyai_minigrid", "BabyAI / Minigrid", "A", "Apache-2.0"),
    "crafter_craftax": CartridgeSchemaSpec("crafter_craftax", "Crafter / Craftax", "A", "MIT"),
    "behavior1k_bddl": CartridgeSchemaSpec("behavior1k_bddl", "BEHAVIOR-1K bddl/", "A", "MIT", allowed_subdirs=("bddl",)),
    "learning_commons_kg_open": CartridgeSchemaSpec("learning_commons_kg_open", "Learning Commons KG Open (Achieve the Core + Math/ELA + Carnegie)", "A", "CC-BY-4.0"),
    "eedi_misconceptions": CartridgeSchemaSpec("eedi_misconceptions", "Eedi Misconceptions Graph", "A", "CC-BY-4.0"),
    "openscied_ms_6_8": CartridgeSchemaSpec("openscied_ms_6_8", "OpenSciEd Middle School (6-8 ONLY)", "A", "CC-BY-4.0", notes="Grades 6-8 only; K-5 & 9-12 excluded"),
    "openstax_stem": CartridgeSchemaSpec("openstax_stem", "OpenStax STEM", "A", "CC-BY-4.0"),
    "nng4": CartridgeSchemaSpec("nng4", "Natural Number Game 4 (Lean 4)", "A", "Apache-2.0"),
    "real_analysis_game": CartridgeSchemaSpec("real_analysis_game", "Real Analysis Game (Lean 4)", "A", "Apache-2.0"),
    "minif2f_lean4": CartridgeSchemaSpec("minif2f_lean4", "miniF2F-lean4", "A", "Apache-2.0"),
    "mathlib4_math_graph": CartridgeSchemaSpec("mathlib4_math_graph", "mathlib4 / uw-math-ai/math-graph (incl. PhysLib)", "A", "Apache-2.0"),
    "ossu_cs_math": CartridgeSchemaSpec("ossu_cs_math", "OSSU CS & Math", "A", "MIT"),
    "atomic_2020": CartridgeSchemaSpec("atomic_2020", "ATOMIC-2020", "A", "CC-BY-4.0"),
    "esco_onet": CartridgeSchemaSpec("esco_onet", "ESCO / O*NET", "A", "CC-BY-4.0"),
    "graph_of_skills": CartridgeSchemaSpec("graph_of_skills", "Graph-of-Skills", "A", "MIT"),
    "skillnet": CartridgeSchemaSpec("skillnet", "SkillNet", "A", "MIT"),
}

# 5 External Read-Only SHA-256-Pinned Tier-B share-alike mounts (NEVER vendored into git!)
TIER_B_MOUNT_SPECS: Dict[str, CartridgeSchemaSpec] = {
    "withmarbleapp/os-taxonomy": CartridgeSchemaSpec(
        "withmarbleapp/os-taxonomy",
        "OS Taxonomy (data/ + schema/ ONLY)",
        "B",
        "ODbL-1.0",
        allowed_subdirs=("data", "schema"),
        forbidden_subdirs=("player",),
        requires_external_mount=True,
    ),
    "griffinhilly/open-knowledge-graph": CartridgeSchemaSpec(
        "griffinhilly/open-knowledge-graph",
        "Open Knowledge Graph",
        "B",
        "CC-BY-SA-4.0",
        requires_external_mount=True,
    ),
    "metacademy/metacademy-content": CartridgeSchemaSpec(
        "metacademy/metacademy-content",
        "Metacademy Content",
        "B",
        "CC-BY-SA-3.0",
        requires_external_mount=True,
    ),
    "commonsense/conceptnet5": CartridgeSchemaSpec(
        "commonsense/conceptnet5",
        "ConceptNet 5 (confidence-filtered & SCC-pruned)",
        "B",
        "CC-BY-SA-4.0",
        requires_external_mount=True,
    ),
    "uw-math-ai/theorem-matching": CartridgeSchemaSpec(
        "uw-math-ai/theorem-matching",
        "UW Math AI Theorem Matching",
        "B",
        "CC-BY-SA-4.0",
        requires_external_mount=True,
    ),
}


def validate_cartridge_license_and_source(
    *,
    source_id: str,
    spdx_license: str,
    path_hint: str = "",
    tier: str = "A",
    vendored: bool = False,
) -> None:
    """Hard CI license & restricted-dataset denylist check."""
    lic = (spdx_license or "").strip()
    lic_upper = lic.upper()
    for pat in DENYLIST_LICENSE_PATTERNS:
        if re.search(pat, lic_upper):
            raise LicensePolicyViolationError(f"Denied SPDX license {spdx_license!r} for source {source_id!r}.")

    # Normalize punctuation separators so variants like `usaco.guide`, `Khan Content`, `openscied/k-5` match!
    raw_probe = f"{source_id} {path_hint}".replace("\\", "/").lower()
    norm_spaced = re.sub(r"[^a-z0-9]+", " ", raw_probe).strip()
    norm_compact = re.sub(r"[^a-z0-9]+", "", raw_probe)
    for bad in DENYLIST_SOURCE_SUBSTRINGS:
        if bad in norm_spaced or bad.replace(" ", "") in norm_compact:
            raise LicensePolicyViolationError(f"Denied restricted source/path matching {bad!r}: {source_id!r} ({path_hint!r}).")

    # Enforce per-spec forbidden_subdirs & allowed_subdirs on path segments (closes `player/index.js` & `os-taxonomy`)
    path_norm = path_hint.replace("\\", "/").lower()
    path_segs = [s for s in path_norm.split("/") if s and s != "."]
    spec = TIER_A_CARTRIDGE_SCHEMAS.get(source_id) or TIER_B_MOUNT_SPECS.get(source_id)
    if "os-taxonomy" in raw_probe or (spec is not None and spec.schema_id == "withmarbleapp/os-taxonomy"):
        if "player" in path_segs:
            raise LicensePolicyViolationError("Denied os-taxonomy/player/ directory; mount data/ and schema/ only.")
        if path_segs and not any(d in path_segs for d in ("data", "schema")):
            raise LicensePolicyViolationError("Denied os-taxonomy path outside data/ or schema/.")
    if spec is not None and path_segs:
        for forb in spec.forbidden_subdirs:
            if forb.lower() in path_segs:
                raise LicensePolicyViolationError(f"Denied forbidden subdir {forb!r} for {source_id!r} ({path_hint!r}).")
        if spec.allowed_subdirs and not any(a.lower() in path_segs for a in spec.allowed_subdirs):
            raise LicensePolicyViolationError(
                f"Path {path_hint!r} for {source_id!r} must reside under one of {spec.allowed_subdirs}."
            )

    if tier == "A":
        if lic not in ALLOWED_TIER_A_LICENSES:
            raise LicensePolicyViolationError(f"License {lic!r} not in Tier-A allowlist for {source_id!r}.")
    elif tier == "B":
        if vendored:
            raise LicensePolicyViolationError(f"Tier-B share-alike source {source_id!r} MUST NOT be vendored into git.")
        if lic not in ALLOWED_TIER_B_LICENSES:
            raise LicensePolicyViolationError(f"License {lic!r} not in Tier-B allowlist for {source_id!r}.")
    else:
        raise LicensePolicyViolationError(f"Unknown cartridge tier {tier!r} for {source_id!r}.")


@dataclass(frozen=True)
class ZPDNode:
    node_id: str
    domain: str
    source_id: str
    spdx_license: str
    hard_prereqs: Tuple[str, ...] = ()
    soft_prereqs: Tuple[str, ...] = ()
    misconception_tags: Tuple[str, ...] = ()
    confidence: float = 1.0
    topo_rank_u16: int = 0


def tarjan_scc_and_toposort(
    node_ids: Sequence[str],
    hard_edges: Sequence[Tuple[str, str]],
) -> Dict[str, int]:
    """Iterative Tarjan SCC acyclicity gate (|SCC| == 1, zero self-loops) + uint16 topo ranks.

    Edge tuple `(u, v)` denotes hard prerequisite `u -> v` (`u` must be mastered before `v`).
    """
    node_set = set(node_ids)
    adj: Dict[str, List[str]] = {n: [] for n in node_ids}
    indeg: Dict[str, int] = {n: 0 for n in node_ids}
    for u, v in hard_edges:
        if u not in node_set or v not in node_set:
            raise ValueError(f"Edge ({u!r}, {v!r}) references unknown ZPD node.")
        if u == v:
            raise ZPDCycleError(f"Self-loop detected on ZPD node {u!r}.")
        adj[u].append(v)
        indeg[v] += 1

    # Iterative Tarjan SCC (stack-safe for 100k+ node knowledge graphs!)
    index_counter = 0
    indices: Dict[str, int] = {}
    lowlink: Dict[str, int] = {}
    on_stack: Set[str] = set()
    tarjan_stack: List[str] = []

    for start in node_ids:
        if start in indices:
            continue
        call_stack: List[Tuple[str, int]] = [(start, 0)]
        indices[start] = lowlink[start] = index_counter
        index_counter += 1
        tarjan_stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, ni = call_stack[-1]
            nbrs = adj[v]
            if ni < len(nbrs):
                call_stack[-1] = (v, ni + 1)
                w = nbrs[ni]
                if w not in indices:
                    indices[w] = lowlink[w] = index_counter
                    index_counter += 1
                    tarjan_stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, 0))
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[v])
                if lowlink[v] == indices[v]:
                    scc: List[str] = []
                    while True:
                        w = tarjan_stack.pop()
                        on_stack.discard(w)
                        scc.append(w)
                        if w == v:
                            break
                    if len(scc) > 1:
                        raise ZPDCycleError(f"Cyclic SCC of size {len(scc)} detected: {sorted(scc)[:6]}")

    # Deterministic Kahn topological ranking clamped into uint16 [0, 65535]
    ready = sorted(n for n, d in indeg.items() if d == 0)
    ranks: Dict[str, int] = {}
    pos = 0
    while ready:
        cur = ready.pop(0)
        ranks[cur] = min(65_535, pos)
        pos += 1
        for nxt in sorted(adj[cur]):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
        ready.sort()
    if len(ranks) != len(node_set):
        raise ZPDCycleError("Topological sort failed to visit all nodes (cycle present).")
    return ranks


def _prune_back_edges_for_soft_graph(
    node_ids: Sequence[str],
    edges: Sequence[Tuple[str, str]],
) -> List[Tuple[str, str]]:
    """Deterministically drop self-loops and DFS back-edges for noisy sources (e.g. ConceptNet5)."""
    seen_order = {n: i for i, n in enumerate(node_ids)}
    # Keep strictly forward edges relative to canonical node order (guaranteed acyclic DAG!).
    kept: List[Tuple[str, str]] = []
    for u, v in edges:
        if u != v and u in seen_order and v in seen_order and seen_order[u] < seen_order[v]:
            kept.append((u, v))
    return kept


@dataclass
class ZPDCartridgeManifest:
    manifest_id: str
    tier: str
    spdx_license: str
    nodes: Dict[str, ZPDNode] = field(default_factory=dict)
    ranks_u16: Dict[str, int] = field(default_factory=dict)
    sha256: str = ""

    def compile_and_validate(self, *, vendored: bool = False, path_hint: str = "") -> None:
        validate_cartridge_license_and_source(
            source_id=self.manifest_id,
            spdx_license=self.spdx_license,
            path_hint=path_hint,
            tier=self.tier,
            vendored=vendored,
        )
        for n in self.nodes.values():
            validate_cartridge_license_and_source(
                source_id=n.source_id,
                spdx_license=n.spdx_license,
                path_hint=path_hint,
                tier=self.tier,
                vendored=vendored,
            )
        hard_edges: List[Tuple[str, str]] = []
        for nid, node in self.nodes.items():
            for pr in node.hard_prereqs:
                hard_edges.append((pr, nid))
        ranks = tarjan_scc_and_toposort(list(self.nodes.keys()), hard_edges)
        self.ranks_u16 = ranks
        self.nodes = {
            nid: ZPDNode(
                node_id=n.node_id,
                domain=n.domain,
                source_id=n.source_id,
                spdx_license=n.spdx_license,
                hard_prereqs=n.hard_prereqs,
                soft_prereqs=n.soft_prereqs,
                misconception_tags=n.misconception_tags,
                confidence=n.confidence,
                topo_rank_u16=ranks[nid],
            )
            for nid, n in self.nodes.items()
        }

    def validate_anchoring(self, *, root_anchors: Optional[Sequence[str]] = None) -> Dict[str, object]:
        """Verify source-positive DAG anchoring & zero floating components."""
        from mote.zpd_dag import validate_source_positive_dag_anchoring

        hard_edges = [
            (pr, nid)
            for nid, node in self.nodes.items()
            for pr in node.hard_prereqs
        ]
        return validate_source_positive_dag_anchoring(
            list(self.nodes.keys()),
            hard_edges,
            root_anchors=root_anchors,
        )


def load_zpd_manifest_file(path: str | Path, *, vendored: bool = True) -> ZPDCartridgeManifest:
    """Load, license-check (incl. resolved symlink target), and Tarjan-validate a Tier-A JSON ZPD manifest."""
    p = Path(path)
    p_res = p.resolve()
    hint = f"{p} {p_res}"
    raw = p_res.read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    tier = str(doc.get("tier", "A"))
    in_repo = p_res.is_relative_to(_REPO_ROOT)
    nodes: Dict[str, ZPDNode] = {}
    for entry in doc.get("nodes", []):
        node = ZPDNode(
            node_id=str(entry["node_id"]),
            domain=str(entry.get("domain", "general")),
            source_id=str(entry["source_id"]),
            spdx_license=str(entry["spdx_license"]),
            hard_prereqs=tuple(str(x) for x in entry.get("hard_prereqs", ())),
            soft_prereqs=tuple(str(x) for x in entry.get("soft_prereqs", ())),
            misconception_tags=tuple(str(x) for x in entry.get("misconception_tags", ())),
            confidence=float(entry.get("confidence", 1.0)),
        )
        nodes[node.node_id] = node
    manifest = ZPDCartridgeManifest(
        manifest_id=str(doc["manifest_id"]),
        tier=tier,
        spdx_license=str(doc["spdx_license"]),
        nodes=nodes,
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    manifest.compile_and_validate(vendored=(vendored or in_repo) if tier == "B" else False, path_hint=hint)
    return manifest


def load_tier_b_pinned_mount(
    spec_id: str,
    file_path: str | Path,
    expected_sha256: str,
    *,
    min_confidence: float = 0.5,
) -> ZPDCartridgeManifest:
    """Load an external, read-only, SHA-256-pinned Tier-B share-alike cartridge (never vendored)."""
    if spec_id not in TIER_B_MOUNT_SPECS:
        raise LicensePolicyViolationError(f"Unknown or unapproved Tier-B mount spec: {spec_id!r}.")
    spec = TIER_B_MOUNT_SPECS[spec_id]
    p = Path(file_path)
    p_res = p.resolve()
    hint = f"{p} {p_res}"
    in_repo = p_res.is_relative_to(_REPO_ROOT)
    validate_cartridge_license_and_source(
        source_id=spec_id,
        spdx_license=spec.spdx_license,
        path_hint=hint,
        tier="B",
        vendored=in_repo,
    )
    raw = p_res.read_bytes()
    actual = hashlib.sha256(raw).hexdigest()
    if actual.lower() != expected_sha256.strip().lower():
        raise ValueError(f"SHA-256 mismatch on Tier-B mount {spec_id}: expected {expected_sha256}, got {actual}.")
    doc = json.loads(raw.decode("utf-8"))
    if "spdx_license" in doc:
        validate_cartridge_license_and_source(
            source_id=spec_id,
            spdx_license=str(doc["spdx_license"]),
            path_hint=hint,
            tier="B",
            vendored=in_repo,
        )
    raw_nodes = [
        e for e in doc.get("nodes", []) if float(e.get("confidence", 1.0)) >= float(min_confidence)
    ]
    for e in raw_nodes:
        # Prevent laundering denied sources/licenses inside a mounted Tier-B JSON payload!
        node_src = str(e.get("source_id", spec_id))
        node_lic = str(e.get("spdx_license", spec.spdx_license))
        node_tier = "A" if (node_lic in ALLOWED_TIER_A_LICENSES and node_src != spec_id) else "B"
        validate_cartridge_license_and_source(
            source_id=node_src,
            spdx_license=node_lic,
            path_hint=hint,
            tier=node_tier,
            vendored=in_repo if node_tier == "B" else False,
        )
    node_ids = [str(e["node_id"]) for e in raw_nodes]
    node_id_set = set(node_ids)
    # Apply deterministic back-edge SCC pruning for noisy graphs like ConceptNet5
    edges = [
        (str(pr), str(e["node_id"]))
        for e in raw_nodes
        for pr in e.get("hard_prereqs", ())
        if str(pr) in node_id_set
    ]
    if spec_id == "commonsense/conceptnet5":
        edges = _prune_back_edges_for_soft_graph(node_ids, edges)
    prereq_map: Dict[str, List[str]] = {nid: [] for nid in node_ids}
    for u, v in edges:
        prereq_map[v].append(u)

    nodes: Dict[str, ZPDNode] = {}
    for e in raw_nodes:
        nid = str(e["node_id"])
        nodes[nid] = ZPDNode(
            node_id=nid,
            domain=str(e.get("domain", "general")),
            source_id=spec_id,
            spdx_license=spec.spdx_license,
            hard_prereqs=tuple(prereq_map[nid]),
            soft_prereqs=tuple(str(x) for x in e.get("soft_prereqs", ()) if str(x) in node_id_set),
            misconception_tags=tuple(str(x) for x in e.get("misconception_tags", ())),
            confidence=float(e.get("confidence", 1.0)),
        )
    manifest = ZPDCartridgeManifest(
        manifest_id=spec_id,
        tier="B",
        spdx_license=spec.spdx_license,
        nodes=nodes,
        sha256=actual,
    )
    manifest.compile_and_validate(vendored=False)
    return manifest


def build_tier_a_seed_spine() -> ZPDCartridgeManifest:
    """Build a lightweight neonatal-to-formal seed spine (zero copyrighted blobs in git)."""
    nodes = {
        "sensorimotor_v1_a1": ZPDNode("sensorimotor_v1_a1", "infancy", "cdc_milestones", "CC0-1.0"),
        "phoneme_babble": ZPDNode("phoneme_babble", "speech", "cmudict", "BSD-2-Clause", hard_prereqs=("sensorimotor_v1_a1",)),
        "first_words": ZPDNode("first_words", "lexicon", "stanford_wordbank_csv", "CC-BY-4.0", hard_prereqs=("phoneme_babble",)),
        "lexical_relations": ZPDNode("lexical_relations", "lexicon", "open_english_wordnet", "CC-BY-4.0", hard_prereqs=("first_words",)),
        "number_sense": ZPDNode("number_sense", "math", "learning_commons_kg_open", "CC-BY-4.0", hard_prereqs=("first_words",), misconception_tags=("off_by_one_count",)),
        "middle_sci_inquiry": ZPDNode("middle_sci_inquiry", "science", "openscied_ms_6_8", "CC-BY-4.0", hard_prereqs=("number_sense",), soft_prereqs=("lexical_relations",)),
        "formal_peano_nng4": ZPDNode("formal_peano_nng4", "formal", "nng4", "Apache-2.0", hard_prereqs=("number_sense",)),
        "formal_analysis": ZPDNode("formal_analysis", "formal", "real_analysis_game", "Apache-2.0", hard_prereqs=("formal_peano_nng4",)),
    }
    m = ZPDCartridgeManifest("mote_tier_a_seed_spine", "A", "Apache-2.0", nodes=nodes)
    m.compile_and_validate(vendored=False)
    return m


class UniversalZPDCurriculumScheduler:
    """Vygotsky ZPD frontier scheduler: ZPD(M) = {v notin M | HardPrereq(v) <= M} ranked by LP_m."""

    def __init__(self, manifests: Sequence[ZPDCartridgeManifest]) -> None:
        self.nodes: Dict[str, ZPDNode] = {}
        hard_edges: List[Tuple[str, str]] = []
        for m in manifests:
            for nid, node in m.nodes.items():
                if nid in self.nodes:
                    continue
                self.nodes[nid] = node
        for nid, node in self.nodes.items():
            for pr in node.hard_prereqs:
                if pr in self.nodes:
                    hard_edges.append((pr, nid))
        self.ranks_u16 = tarjan_scc_and_toposort(list(self.nodes.keys()), hard_edges)
        self.mastered: Set[str] = set()
        self.lp_scores: Dict[str, float] = {nid: 0.5 for nid in self.nodes}
        self._node_obs_counts: Dict[str, int] = {nid: 0 for nid in self.nodes}
        self._node_pos_lp_counts: Dict[str, int] = {nid: 0 for nid in self.nodes}
        self._node_cum_lp: Dict[str, float] = {nid: 0.0 for nid in self.nodes}
        self.misconception_questions: List[EpistemicQuestion] = []

    @property
    def remaining_count(self) -> int:
        return len(self.nodes) - len(self.mastered)

    def frontier(self) -> List[ZPDNode]:
        """Exact ZPD(M) = {v notin M | HardPrereq(v) <= M} ordered by LP_m + soft curiosity."""
        out: List[Tuple[float, int, ZPDNode]] = []
        for nid, node in self.nodes.items():
            if nid in self.mastered:
                continue
            hard_ok = all((pr not in self.nodes) or (pr in self.mastered) for pr in node.hard_prereqs)
            if not hard_ok:
                continue
            soft_bonus = 0.08 * sum(1.0 for sp in node.soft_prereqs if sp in self.mastered)
            score = self.lp_scores.get(nid, 0.5) + soft_bonus
            out.append((score, -self.ranks_u16[nid], node))
        out.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [t[2] for t in out]

    def update_lp(self, node_id: str, lp_value: float) -> None:
        if node_id not in self.nodes:
            return
        lp_clamped = max(0.0, float(lp_value))
        self.lp_scores[node_id] = lp_clamped
        self._node_obs_counts[node_id] = self._node_obs_counts.get(node_id, 0) + 1
        if lp_clamped > 1e-6:
            self._node_pos_lp_counts[node_id] = self._node_pos_lp_counts.get(node_id, 0) + 1
            self._node_cum_lp[node_id] = self._node_cum_lp.get(node_id, 0.0) + lp_clamped
        if node_id not in self.mastered:
            node = self.nodes[node_id]
            hard_ok = all((pr not in self.nodes) or (pr in self.mastered) for pr in node.hard_prereqs)
            if (
                hard_ok
                and self._node_obs_counts[node_id] >= 8
                and self._node_pos_lp_counts.get(node_id, 0) >= 3
                and self._node_cum_lp.get(node_id, 0.0) >= 1e-4
            ):
                self.mark_mastered(node_id, verified=True)

    def probe_misconception(
        self,
        node_id: str,
        observed_tag: str,
        *,
        tick: int = 0,
    ) -> Optional[EpistemicQuestion]:
        """Emit structured abstention when response matches a diagnostic misconception trap."""
        node = self.nodes.get(node_id)
        if node is None or observed_tag not in node.misconception_tags:
            return None
        q = EpistemicQuestion(
            why_syndrome="misconception_syndrome_detected",
            what_anchor=f"{node_id}:{observed_tag}",
            where_area=30,  # canonical DLPFC_BA46 executive check
            sigma_bilat=1.0,
            tick=int(tick),
        )
        self.misconception_questions.append(q)
        return q

    def mark_mastered(self, node_id: str, *, verified: bool = True) -> int:
        """Promote a verified node into M, monotonically reducing N - |M| by 1."""
        if not verified or node_id not in self.nodes:
            return self.remaining_count
        self.mastered.add(node_id)
        return self.remaining_count

    def validate_all_licenses(self) -> Dict[str, object]:
        for n in self.nodes.values():
            tier = "B" if n.spdx_license in ALLOWED_TIER_B_LICENSES else "A"
            validate_cartridge_license_and_source(
                source_id=n.source_id,
                spdx_license=n.spdx_license,
                tier=tier,
                vendored=False,
            )
        return {
            "node_count": len(self.nodes),
            "mastered_count": len(self.mastered),
            "remaining_count": self.remaining_count,
            "tier_a_schemas_registered": len(TIER_A_CARTRIDGE_SCHEMAS),
            "tier_b_specs_registered": len(TIER_B_MOUNT_SPECS),
        }
