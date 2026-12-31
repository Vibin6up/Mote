# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Unified Mote v1.3.0 Full-Puzzle Integration, Hardening & Live Hardware Audit."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from mote.callosum import (
    claustrum_gnw_s4_cubature_consolidate,
    godement_su2_interchange_step,
    heisenberg_bilateral_order_commutator,
    poincare_mincyc_s4_loop,
)
from mote.cerebellum_4claw import (
    CEREBELLUM_MODE_SPARSE_TERNARY_6BIT,
    MarrAlbus4ClawCerebellum,
)
from mote.column_engine import (
    SparseMoteColumnPool,
    compute_laminar_3d_vorticity_governor,
)
from mote.column_spec import (
    MOTE_SUBSTRATE_VERSION,
    TILE_FORMAT_V3_GENOMIC_TERNARY,
    TILE_FORMAT_V3_HYBRID_PFC_NF4,
)
from mote.cuda_kernels import build_and_load_sm86_lib
from mote.dream_node import BlindEvalProbe, ShadowDreamVerifierNode
from mote.growth import certify_productive_arbor_seed
from mote.nf4 import (
    INT32_L1_SAFE_MAX_TERNARY_MACS,
    check_16384_mac_int32_l1_guard,
    half_address_xor_parity_recover,
    pack_base3_6tap_10bit,
    unpack_base3_6tap_10bit,
)
from mote.scale_bench import run_five_rung_scale_benchmark
from mote.tori import ToriMind, ToriSeedConfig
from mote.zpd_curriculum import UniversalZPDCurriculumScheduler, build_tier_a_seed_spine
from mote.zpd_dag import validate_feedback_safe_weighted_rank

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return str(device)


_BANNED_LEAN_TOKENS = (
    "sorry",
    "admit",
    "axiom",
    "unsafe",
    "extern",
    "implemented_by",
    "native_decide",
    "bv_decide",
    "csimp",
    "opaque",
    "elab",
    "macro",
    "macro_rules",
    "syntax",
    "set_option",
    "partial",
    "initialize",
    "builtin_initialize",
)

_BANNED_LEAN_PATTERNS = (
    r"\blocal\s+instance\b",
    r"\battribute\s*\[[^\]]*instance[^\]]*\]",
    r"#eval\b",
    r"\bimport\s+Lean\b",
)

_ALLOWED_LEAN_AXIOMS = frozenset({"propext", "Quot.sound", "Classical.choice"})


def _strip_lean_comments(text: str) -> str:
    """Strip nested Lean `/- ... -/` block comments and `--` line comments, preserving string literals."""
    out: List[str] = []
    i = 0
    n = len(text)
    depth = 0
    in_str = False
    while i < n:
        ch = text[i]
        ch2 = text[i : i + 2]
        if depth == 0 and in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(text[i + 1])
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
            continue
        if depth == 0 and ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch2 == "/-":
            depth += 1
            i += 2
            continue
        if depth > 0 and ch2 == "-/":
            depth -= 1
            i += 2
            continue
        if depth == 0 and ch2 == "--":
            j = text.find("\n", i + 2)
            i = n if j < 0 else j
            continue
        if depth == 0:
            out.append(ch)
        i += 1
    return "".join(out)


def _find_lake() -> Optional[str]:
    found = shutil.which("lake")
    if found:
        return found
    elan = Path.home() / ".elan" / "bin" / "lake"
    return str(elan) if elan.exists() else None


def _verify_live_lean_axioms(target_dir: Path, lock: Dict[str, Any]) -> Dict[str, Any]:
    lake = _find_lake()
    if lake is None:
        return {"ok": False, "reason": "lake_not_installed", "audited_theorems": 0}
    theorems_map = lock.get("theorems", {})
    lines: List[str] = []
    expected_count = 0
    for fname in sorted(theorems_map.keys()):
        lines.append(f"import {fname.replace('.lean', '')}")
    for fname in sorted(theorems_map.keys()):
        mod = fname.replace(".lean", "")
        for tname in theorems_map[fname]:
            ns = "Mote" if mod == "ColumnMoEAndClusterTopology" else f"Mote.{mod}"
            lines.append(f"#print axioms {ns}.{tname}")
            expected_count += 1
    env = {**os.environ, "PATH": f"{Path(lake).parent}:{os.environ.get('PATH', '')}"}
    proc = subprocess.run(
        [lake, "env", "lean", "--stdin"],
        cwd=str(target_dir),
        env=env,
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "ok": False,
            "reason": "axiom_audit_failed",
            "audited_theorems": 0,
            "stderr": (proc.stderr or proc.stdout)[:400],
        }
    merged: List[str] = []
    for raw in proc.stdout.splitlines():
        s = raw.strip()
        if not s:
            continue
        if merged and not s.startswith("'"):
            merged[-1] = merged[-1] + " " + s
        else:
            merged.append(s)
    bad: List[Dict[str, Any]] = []
    seen = 0
    for line in merged:
        m_dep = re.match(r"'([^']+)'\s+depends on axioms:\s*\[([^\]]*)\]", line)
        m_none = re.match(r"'([^']+)'\s+does not depend on any axioms", line)
        if m_dep:
            seen += 1
            ax = [a.strip() for a in m_dep.group(2).split(",") if a.strip()]
            disallowed = [a for a in ax if a not in _ALLOWED_LEAN_AXIOMS]
            if disallowed:
                bad.append({"theorem": m_dep.group(1), "disallowed": disallowed})
        elif m_none:
            seen += 1
    if seen != expected_count:
        return {"ok": False, "reason": f"axiom_count_mismatch:{seen}!={expected_count}", "audited_theorems": seen}
    if bad:
        return {"ok": False, "reason": "disallowed_axioms", "bad": bad[:5], "audited_theorems": seen}
    return {"ok": True, "audited_theorems": seen, "allowed_axioms": sorted(_ALLOWED_LEAN_AXIOMS)}


def _audit_lean_lock(lean_dir: Optional[Path] = None, *, check_axioms: bool = True) -> Dict[str, Any]:
    target_dir = (_REPO_ROOT / "lean" / "MoteInvariants") if lean_dir is None else Path(lean_dir)
    lock_path = target_dir / "SPEC_LOCK.json"
    if not lock_path.is_file():
        return {"ok": False, "error": "missing_spec_lock"}
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    files_map = lock.get("files", {})
    theorems_map = lock.get("theorems", {})
    banned_re = re.compile(r"\b(?:" + "|".join(_BANNED_LEAN_TOKENS) + r")\b")
    banned_hits: List[str] = []
    hash_mismatches: List[str] = []
    theorem_errors: List[str] = []
    meta_errors: List[str] = []

    if set(files_map.keys()) != set(theorems_map.keys()):
        meta_errors.append("files_theorems_key_mismatch")

    meta_files = lock.get("meta_files", {})
    lf_path = target_dir / "lakefile.lean"
    if not lf_path.is_file():
        meta_errors.append("missing_lakefile.lean")
    else:
        lf_code = _strip_lean_comments(lf_path.read_text(encoding="utf-8"))
        m_roots = re.search(r"roots\s*:=\s*#\[([^\]]*)\]", lf_code, flags=re.DOTALL)
        lake_roots = re.findall(r"`([A-Za-z0-9_]+)", m_roots.group(1)) if m_roots else []
        expected_roots = {fn.replace(".lean", "") for fn in files_map.keys()}
        if not lake_roots or set(lake_roots) != expected_roots:
            meta_errors.append("lakefile_roots_mismatch")
        for m in banned_re.finditer(lf_code):
            banned_hits.append(f"lakefile.lean:{m.group(0)}")
        for pat in _BANNED_LEAN_PATTERNS:
            if re.search(pat, lf_code):
                banned_hits.append(f"lakefile.lean:{pat}")
        if "moreLeanArgs" in lf_code:
            meta_errors.append("forbidden_moreLeanArgs")
    for mname in ("lakefile.lean", "lean-toolchain"):
        mp = target_dir / mname
        if not mp.is_file():
            meta_errors.append(f"missing_{mname}")
        elif mname not in meta_files:
            meta_errors.append(f"unlocked_{mname}")
        elif hashlib.sha256(mp.read_bytes()).hexdigest() != meta_files[mname]:
            hash_mismatches.append(mname)
        elif mname == "lean-toolchain":
            tc_txt = mp.read_text(encoding="utf-8").strip()
            exp_ver = str(lock.get("lean_version", "")).strip()
            if exp_ver and exp_ver not in tc_txt:
                meta_errors.append("lean_toolchain_version_mismatch")

    thm_count = 0
    for fname, expected_sha in files_map.items():
        fpath = target_dir / fname
        if not fpath.is_file():
            hash_mismatches.append(fname)
            continue
        raw = fpath.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha:
            hash_mismatches.append(fname)
        stripped = _strip_lean_comments(raw.decode("utf-8"))
        for m in banned_re.finditer(stripped):
            banned_hits.append(f"{fname}:{m.group(0)}")
        for pat in _BANNED_LEAN_PATTERNS:
            if re.search(pat, stripped):
                banned_hits.append(f"{fname}:{pat}")
        expected_thms = [str(t) for t in theorems_map.get(fname, [])]
        if len(expected_thms) != len(set(expected_thms)):
            theorem_errors.append(f"{fname}:duplicate_theorems")
        for tname in expected_thms:
            if not re.search(rf"\btheorem\s+{re.escape(tname)}\b", stripped):
                theorem_errors.append(f"{fname}:missing:{tname}")
            thm_count += 1
        public_thms = re.findall(
            r"(?m)^\s*(?:@\[[^\]]*\]\s*)*(?:protected\s+)?theorem\s+([A-Za-z0-9_']+)\b",
            stripped,
        )
        extra = sorted(set(public_thms) - set(expected_thms))
        if extra:
            theorem_errors.append(f"{fname}:unlocked:{','.join(extra)}")
        if check_axioms:
            olean = target_dir / ".lake" / "build" / "lib" / fname.replace(".lean", ".olean")
            if not olean.is_file():
                meta_errors.append(f"missing_olean:{fname}")
            elif olean.stat().st_mtime + 1e-3 < fpath.stat().st_mtime:
                meta_errors.append(f"stale_olean:{fname}")

    ax_res: Dict[str, Any] = {"ok": True, "skipped": True, "audited_theorems": 0}
    if check_axioms and len(meta_errors) == 0 and len(hash_mismatches) == 0 and len(banned_hits) == 0 and len(theorem_errors) == 0:
        ax_res = _verify_live_lean_axioms(target_dir, lock)

    ok = (
        not lock.get("mathlib", True)
        and len(meta_errors) == 0
        and len(hash_mismatches) == 0
        and len(banned_hits) == 0
        and len(theorem_errors) == 0
        and bool(ax_res.get("ok"))
        and len(files_map) >= 9
        and thm_count >= 72
    )
    return {
        "ok": ok,
        "files": len(files_map),
        "theorems": thm_count,
        "lean_version": lock.get("lean_version"),
        "mathlib": bool(lock.get("mathlib", True)),
        "meta_errors": meta_errors,
        "hash_mismatches": hash_mismatches,
        "banned_hits": banned_hits,
        "theorem_errors": theorem_errors,
        "clean_axioms": bool(ax_res.get("ok")),
        "audited_theorems": int(ax_res.get("audited_theorems", 0)),
        "axiom_reason": ax_res.get("reason"),
    }


def _audit_cuda_kernel(dev_str: str, *, mode: str = "standard") -> Dict[str, Any]:
    if not dev_str.startswith("cuda") or not torch.cuda.is_available():
        return {"ok": (mode != "deployment"), "skipped": True, "reason": "cpu_only"}
    try:
        _, rep = build_and_load_sm86_lib(force_rebuild=False)
        return {
            "ok": bool(rep.ptxas_verified and rep.zero_spills),
            "skipped": False,
            "arch": rep.arch,
            "ptxas_verified": bool(rep.ptxas_verified),
            "zero_spills": bool(rep.zero_spills),
            "max_stack_bytes": int(rep.max_stack_bytes),
            "max_spill_stores": int(rep.max_spill_stores),
            "max_spill_loads": int(rep.max_spill_loads),
            "max_registers": int(rep.max_registers),
        }
    except Exception as exc:
        return {"ok": False, "skipped": False, "error": str(exc)}


def _audit_module27_and_puzzle(dev_str: str, *, quick: bool) -> Dict[str, Any]:
    dev = torch.device(dev_str)
    # 1. Module 27 combinator tesseract & finite S-algebra seed certificate (AST-checked)
    cert_ok = certify_productive_arbor_seed(has_i=True, has_b=True, has_c=True, has_k=False, term_tokens=("S", "T", "T"))
    cert_spiral = certify_productive_arbor_seed(term_tokens=("S", "T"))
    cert_axon = certify_productive_arbor_seed(term_tokens=("S", "T", "n"))
    cert_nonprod = certify_productive_arbor_seed(term_tokens=("T", ("T", "S")))
    cert_k = certify_productive_arbor_seed(has_i=True, has_b=True, has_c=True, has_k=True, term_tokens=("K", "S"))
    cert_noc = certify_productive_arbor_seed(has_i=True, has_b=True, has_c=False, has_k=False, term_tokens=("S", "B"))
    tesseract_ok = (
        cert_ok.reversible_branching_capable
        and cert_ok.s_algebra_sound
        and cert_ok.morphology == "dendritic"
        and cert_ok.s_algebra_value == 1
        and cert_spiral.morphology == "spiral"
        and cert_axon.morphology == "axon"
        and cert_nonprod.morphology == "non_productive"
        and cert_k.erasing_collapse
        and not cert_k.reversible_branching_capable
        and not cert_noc.reversible_branching_capable
    )

    # 2. Module 27 3D laminar vorticity governor & Beltrami lock
    w_vec = torch.tensor([[0.0, 0.0, 2.0]], dtype=torch.float64)
    v_bel = torch.tensor([[0.0, 0.0, 1.5]], dtype=torch.float64)
    s_tf = torch.tensor([[[0.1, 0.0, 0.0], [0.0, -0.05, 0.0], [0.0, 0.0, -0.05]]], dtype=torch.float64)
    v_gen = torch.tensor([[1.2, -0.7, 0.4]], dtype=torch.float64)
    s_gen = torch.tensor([[[0.2, 0.15, -0.1], [0.15, -0.05, 0.08], [-0.1, 0.08, -0.15]]], dtype=torch.float64)
    rep_bel = compute_laminar_3d_vorticity_governor(v_bel, s_tf, w_vec, viscous_nu=0.5)
    rep_gen = compute_laminar_3d_vorticity_governor(v_gen, s_gen, w_vec, viscous_nu=0.5)
    vort_ok = (
        rep_bel.beltrami_defect_sq == 0.0
        and rep_bel.lamb_ellipse_residual < 1e-12
        and rep_gen.lamb_ellipse_residual < 1e-12
        and rep_gen.krylov_chirality_bound_ok
    )

    # 3. Half-Address 27+27, INT32 L1 guard, MinCyc S^4, Godement SU(2), Heisenberg & Claustrum S^4/Delta_5
    gen = torch.Generator().manual_seed(20261231)
    bits = torch.randint(0, 2, (64, 8), generator=gen, dtype=torch.int32)
    p_tot = bits.sum(dim=-1) & 1
    xor_ok = bool(torch.equal(half_address_xor_parity_recover(p_tot, bits[:, 1:]), bits[:, 0]))
    taps = torch.randint(-1, 2, (4, 256, 6), generator=gen, dtype=torch.int8)
    b3_ok = bool(torch.equal(unpack_base3_6tap_10bit(pack_base3_6tap_10bit(taps)), taps))
    l1_ok = bool(check_16384_mac_int32_l1_guard(INT32_L1_SAFE_MAX_TERNARY_MACS)["safe_int32"])

    u_l = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float64)
    psi_w = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float64)
    r_r = torch.tensor([0.6, 0.0, 0.8, 0.0], dtype=torch.float64)
    god = godement_su2_interchange_step(u_l, psi_w, r_r)
    god_ok = float(god["interchange_defect"]) < 1e-12

    p4 = torch.tensor([0.5, 0.5, 0.5, 0.5], dtype=torch.float64)
    p4_r = torch.tensor([0.5, -0.5, 0.5, -0.5], dtype=torch.float64)
    claustrum = claustrum_gnw_s4_cubature_consolidate(p4, p4_r, loop_phase_t=1.0)
    mc_bnd = poincare_mincyc_s4_loop(torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64), loop_phase_t=1.7)
    north_pole = torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0], dtype=torch.float64)
    pole_err = float((mc_bnd - north_pole).abs().max().item())
    heis = heisenberg_bilateral_order_commutator(p4, p4_r)
    s4_ok = pole_err < 1e-12 and isinstance(claustrum, dict) and isinstance(heis, dict)

    # 4. ZPD manifest + feedback-safe rank
    sched = UniversalZPDCurriculumScheduler([build_tier_a_seed_spine()])
    zpd_sum = sched.validate_all_licenses()
    rank_ok = True
    try:
        validate_feedback_safe_weighted_rank(
            node_ids=["a", "b"],
            hard_edges=[("a", "b")],
            feedback_edges=[("b", "a", 1, -1)],
            root_anchors=["a"],
        )
    except Exception:
        rank_ok = False

    # 5. Live integrated ToriMind (enable_full_puzzle=True + attached 6-bit cerebellum)
    t0 = time.perf_counter()
    tori = ToriMind(
        pool_capacity_motes=256,
        device=dev_str,
        tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY,
        enable_full_puzzle=True,
    )
    cb = MarrAlbus4ClawCerebellum(
        n_cells=4_096,
        cerebellum_mode=CEREBELLUM_MODE_SPARSE_TERNARY_6BIT,
        device=dev,
    )
    tori.attach_cerebellum(cb)
    n_ticks = 4 if quick else 8
    finite_ok = True
    try:
        for _ in range(n_ticks):
            rep = tori.step_awake_tick(dt=0.025, cortical_inner_steps=2)
            if not (
                math.isfinite(rep.witness_norm_sq)
                and math.isfinite(rep.witness_kl_surprise)
                and math.isfinite(rep.gnw_associator_norm)
                and math.isfinite(rep.empowerment_bits)
            ):
                finite_ok = False
        puzzle_wired_ok = (
            tori._last_claustrum_cubature is not None
            and tori._last_vorticity_report is not None
            and finite_ok
        )
    finally:
        tori.close()
    dt_tori_ms = (time.perf_counter() - t0) * 1000.0

    # 6. Pool v3 device-native smoke
    pool = SparseMoteColumnPool(n_motes=64, device=dev, tile_format=TILE_FORMAT_V3_GENOMIC_TERNARY, max_awake=64)
    try:
        act = torch.arange(32, dtype=torch.int32, device=dev)
        out = pool.step_sparse(act, steps=2, use_cuda_kernel=(dev.type == "cuda"), validate_ids=False)
        pool_ok = bool(torch.isfinite(out.l5_out).all().item()) and int(out.launch_rc) == 0
    finally:
        pool.control_plane.close()

    ok = all((tesseract_ok, vort_ok, xor_ok, b3_ok, l1_ok, god_ok, s4_ok, rank_ok, puzzle_wired_ok, pool_ok))
    return {
        "ok": ok,
        "tesseract_ok": tesseract_ok,
        "vorticity_ok": vort_ok,
        "beltrami_defect_sq": rep_bel.beltrami_defect_sq,
        "lamb_ellipse_residual": rep_gen.lamb_ellipse_residual,
        "half_addr_xor_ok": xor_ok,
        "base3_6tap_ok": b3_ok,
        "int32_l1_guard_ok": l1_ok,
        "godement_su2_ok": god_ok,
        "s4_claustrum_ok": s4_ok,
        "zpd_nodes": int(zpd_sum["node_count"]),
        "tori_integrated_ok": puzzle_wired_ok,
        "tori_ticks": n_ticks,
        "tori_elapsed_ms": round(dt_tori_ms, 2),
        "pool_v3_ok": pool_ok,
    }


def _audit_deployment_readiness(dev_str: str) -> Dict[str, Any]:
    """Deployment-mode check: growth headroom, finite Phi, non-zero g_plast, <25 ms tick & dream guard."""
    tori = ToriMind(
        cfg=ToriSeedConfig(initial_motes=16),
        pool_capacity_motes=24,
        device=dev_str,
        tile_format=TILE_FORMAT_V3_HYBRID_PFC_NF4,
        enable_full_puzzle=True,
    )
    try:
        # Warmup tick
        tori.step_awake_tick(dt=0.025, cortical_inner_steps=2)
        max_step_ms = 0.0
        finite_ok = True
        cam = torch.rand((64, 64, 3), generator=torch.Generator().manual_seed(77))
        for _ in range(8):
            t0 = time.perf_counter()
            rep = tori.step_awake_tick(camera_rgb=cam, dt=0.025, cortical_inner_steps=2)
            max_step_ms = max(max_step_ms, (time.perf_counter() - t0) * 1000.0)
            if not (math.isfinite(rep.witness_norm_sq) and math.isfinite(rep.gnw_associator_norm)):
                finite_ok = False
        # Verify ShadowDreamVerifierNode rejects empty blind probes
        dream = ShadowDreamVerifierNode()
        empty_res = dream.run_sleep_cycle(tori, replay_episodes=[], blind_probes=[])
        empty_rejected = not bool(empty_res.committed)
        # Verify positive finite probe evaluation path executes
        probe_dim = int(tori.holon.dim)
        k_vec = torch.zeros((probe_dim,), dtype=torch.float32)
        k_vec[0] = 1.0
        probe = BlindEvalProbe(
            probe_id="deploy_probe_0",
            key=k_vec,
            expected_value=k_vec.clone(),
        )
        tori.holon.write_verified_episode("deploy_ep_0", probe.key, probe.expected_value)
        ok_res = dream.run_sleep_cycle(tori, replay_episodes=[], blind_probes=[probe])
        latency_ok = max_step_ms < 25.0
        return {
            "ok": bool(finite_ok and empty_rejected and ok_res.committed and latency_ok),
            "finite_ok": finite_ok,
            "empty_dream_rejected": empty_rejected,
            "valid_probe_passed": bool(ok_res.committed),
            "max_step_ms": round(max_step_ms, 3),
        }
    finally:
        tori.close()


def run_full_mote_audit(
    *,
    device: str = "auto",
    quick: bool = False,
    mode: str = "standard",
) -> Dict[str, Any]:
    """Run complete Mote v1.3.0 formal-lock, live axiom, CUDA spill, Module 27, ToriMind & scale audit."""
    if mode not in ("standard", "deployment"):
        raise ValueError(f"Unsupported audit mode {mode!r}; expected 'standard' or 'deployment'.")
    dev_str = _resolve_device(device)
    lean = _audit_lean_lock()
    cuda = _audit_cuda_kernel(dev_str, mode=mode)
    puzzle = _audit_module27_and_puzzle(dev_str, quick=quick)
    deploy: Optional[Dict[str, Any]] = _audit_deployment_readiness(dev_str) if mode == "deployment" else None
    scale: Optional[Dict[str, object]] = None
    if not quick:
        scale = run_five_rung_scale_benchmark(device=dev_str, dma_iters=8, step_iters=3)
    ok = bool(lean.get("ok") and cuda.get("ok") and puzzle.get("ok") and (True if deploy is None else deploy.get("ok")))
    return {
        "version": MOTE_SUBSTRATE_VERSION,
        "mode": mode,
        "device": dev_str,
        "quick": bool(quick),
        "ok": ok,
        "lean": lean,
        "cuda": cuda,
        "puzzle": puzzle,
        "deployment": deploy,
        "scale_bench": scale,
    }


def format_full_audit_report(result: Dict[str, Any]) -> str:
    lean = result["lean"]
    cuda = result["cuda"]
    puz = result["puzzle"]
    lines = [
        f"[mote full-audit v{result['version']}] ok={result['ok']} device={result['device']} quick={result['quick']}",
        f"  Lean lock: ok={lean['ok']} files={lean.get('files')} theorems={lean.get('theorems')} "
        f"axioms={lean.get('audited_theorems')} mathlib={lean.get('mathlib')} banned={len(lean.get('banned_hits', []))}",
        f"  CUDA SM_86: ok={cuda['ok']} skipped={cuda.get('skipped', False)} "
        f"ptxas_verified={cuda.get('ptxas_verified')} zero_spills={cuda.get('zero_spills')} "
        f"stack={cuda.get('max_stack_bytes')}B regs={cuda.get('max_registers')}",
        f"  Puzzle/Mod27: ok={puz['ok']} tesseract={puz['tesseract_ok']} vorticity={puz['vorticity_ok']} "
        f"ellipse_res={puz['lamb_ellipse_residual']:.2e} tori_wired={puz['tori_integrated_ok']} "
        f"({puz['tori_ticks']} ticks in {puz['tori_elapsed_ms']:.1f} ms) pool_v3={puz['pool_v3_ok']}",
    ]
    sb = result.get("scale_bench")
    if isinstance(sb, dict):
        dma = sb["dma_2mib"]
        st = sb["step_k512"]
        cod = sb["codecs"]
        lines.append(
            f"  Scale bench: DMA H2D={dma['h2d_gb_s']:.2f} D2H={dma['d2h_gb_s']:.2f} GB/s | "
            f"k512={st['ms_per_tick']:.3f} ms ({st['hz']:.1f} Hz) | "
            f"v3_b64={cod['v3_768b_mb_s']:.1f} MB/s v3_2mib={cod['v3_768b_slab_2mib_mb_s']:.1f} MB/s "
            f"cb_6b={cod['cb_6bit_fwd_ms']:.3f} ms"
        )
    return "\n".join(lines)
