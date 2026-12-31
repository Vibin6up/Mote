# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Unified Mote v1.2.0 Full-Puzzle Integration, Hardening & Live Hardware Audit."""

from __future__ import annotations

import hashlib
import json
import math
import re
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
)
from mote.cuda_kernels import build_and_load_sm86_lib
from mote.growth import certify_productive_arbor_seed
from mote.nf4 import (
    INT32_L1_SAFE_MAX_TERNARY_MACS,
    check_16384_mac_int32_l1_guard,
    half_address_xor_parity_recover,
    pack_base3_6tap_10bit,
    unpack_base3_6tap_10bit,
)
from mote.scale_bench import run_five_rung_scale_benchmark
from mote.tori import ToriMind
from mote.zpd_curriculum import UniversalZPDCurriculumScheduler, build_tier_a_seed_spine
from mote.zpd_dag import validate_feedback_safe_weighted_rank

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return str(device)


def _strip_lean_comments(text: str) -> str:
    """Strip nested Lean `/- ... -/` block comments and `--` line comments."""
    out: List[str] = []
    i = 0
    n = len(text)
    depth = 0
    while i < n:
        if depth == 0 and text[i : i + 2] == "--":
            j = text.find("\n", i + 2)
            i = n if j < 0 else j
            continue
        if text[i : i + 2] == "/-":
            depth += 1
            i += 2
            continue
        if depth > 0 and text[i : i + 2] == "-/":
            depth -= 1
            i += 2
            continue
        if depth == 0:
            out.append(text[i])
        i += 1
    return "".join(out)


def _audit_lean_lock() -> Dict[str, Any]:
    lock_path = _REPO_ROOT / "lean" / "MoteInvariants" / "SPEC_LOCK.json"
    if not lock_path.is_file():
        return {"ok": False, "error": "missing_spec_lock"}
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    banned_re = re.compile(
        r"\b(?:sorry|admit|axiom|unsafe|extern|implemented_by|native_decide|bv_decide|set_option|partial)\b"
    )
    banned_hits: List[str] = []
    hash_mismatches: List[str] = []
    thm_count = 0
    for fname, expected_sha in lock.get("files", {}).items():
        fpath = _REPO_ROOT / "lean" / "MoteInvariants" / fname
        if not fpath.is_file():
            hash_mismatches.append(fname)
            continue
        raw = fpath.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha:
            hash_mismatches.append(fname)
        stripped = _strip_lean_comments(raw.decode("utf-8"))
        for m in banned_re.finditer(stripped):
            banned_hits.append(f"{fname}:{m.group(0)}")
        thm_count += len(lock.get("theorems", {}).get(fname, []))
    ok = (
        not lock.get("mathlib", True)
        and len(hash_mismatches) == 0
        and len(banned_hits) == 0
        and len(lock.get("files", {})) >= 9
        and thm_count >= 72
    )
    return {
        "ok": ok,
        "files": len(lock.get("files", {})),
        "theorems": thm_count,
        "lean_version": lock.get("lean_version"),
        "mathlib": bool(lock.get("mathlib", True)),
        "hash_mismatches": hash_mismatches,
        "banned_hits": banned_hits,
    }


def _audit_cuda_kernel(dev_str: str) -> Dict[str, Any]:
    if not dev_str.startswith("cuda") or not torch.cuda.is_available():
        return {"ok": True, "skipped": True, "reason": "cpu_only"}
    try:
        _, rep = build_and_load_sm86_lib(force_rebuild=False)
        return {
            "ok": bool(rep.zero_spills),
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
    # 1. Module 27 combinator tesseract & finite S-algebra seed certificate
    cert_ok = certify_productive_arbor_seed(has_i=True, has_b=True, has_c=True, has_k=False, term_tokens=("S", "T", "T"))
    cert_spiral = certify_productive_arbor_seed(term_tokens=("S", "T"))
    cert_axon = certify_productive_arbor_seed(term_tokens=("S", "T", "n"))
    cert_k = certify_productive_arbor_seed(has_i=True, has_b=True, has_c=True, has_k=True, term_tokens=("K", "S"))
    cert_noc = certify_productive_arbor_seed(has_i=True, has_b=True, has_c=False, has_k=False, term_tokens=("S", "B"))
    tesseract_ok = (
        cert_ok.reversible_branching_capable
        and cert_ok.s_algebra_sound
        and cert_ok.morphology == "dendritic"
        and cert_ok.s_algebra_value == 1
        and cert_spiral.morphology == "spiral"
        and cert_axon.morphology == "axon"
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


def run_full_mote_audit(*, device: str = "auto", quick: bool = False) -> Dict[str, Any]:
    """Run complete Mote v1.2.0 formal-lock, CUDA spill, Module 27, ToriMind & scale audit."""
    dev_str = _resolve_device(device)
    lean = _audit_lean_lock()
    cuda = _audit_cuda_kernel(dev_str)
    puzzle = _audit_module27_and_puzzle(dev_str, quick=quick)
    scale: Optional[Dict[str, object]] = None
    if not quick:
        scale = run_five_rung_scale_benchmark(device=dev_str, dma_iters=8, step_iters=3)
    ok = bool(lean.get("ok") and cuda.get("ok") and puzzle.get("ok"))
    return {
        "version": MOTE_SUBSTRATE_VERSION,
        "device": dev_str,
        "quick": bool(quick),
        "ok": ok,
        "lean": lean,
        "cuda": cuda,
        "puzzle": puzzle,
        "scale_bench": scale,
    }


def format_full_audit_report(result: Dict[str, Any]) -> str:
    lean = result["lean"]
    cuda = result["cuda"]
    puz = result["puzzle"]
    lines = [
        f"[mote full-audit v{result['version']}] ok={result['ok']} device={result['device']} quick={result['quick']}",
        f"  Lean lock: ok={lean['ok']} files={lean.get('files')} theorems={lean.get('theorems')} "
        f"mathlib={lean.get('mathlib')} banned={len(lean.get('banned_hits', []))}",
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
