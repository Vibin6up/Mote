# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""ctypes loader and nvcc arch-aware compiler for Mote's standalone zero-spill CUDA library."""

from __future__ import annotations

import ctypes
import hashlib
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import torch

_CU_PATH = Path(__file__).resolve().parent / "cuda" / "mote_column_moe.cu"
_BUILD_DIR = Path(__file__).resolve().parent.parent / ".mote_state" / "build"


@dataclass(frozen=True)
class KernelResourceReport:
    so_path: str
    ptxas_log: str
    arch: str
    max_stack_bytes: int
    max_spill_stores: int
    max_spill_loads: int
    max_registers: int
    ptxas_verified: bool = True

    @property
    def zero_spills(self) -> bool:
        return (
            self.ptxas_verified
            and self.max_stack_bytes == 0
            and self.max_spill_stores == 0
            and self.max_spill_loads == 0
        )


def _find_nvcc() -> str:
    found = shutil.which("nvcc")
    if found:
        return found
    cuda_home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    cand = Path(cuda_home) / "bin" / "nvcc"
    if cand.is_file():
        return str(cand)
    raise RuntimeError("nvcc not found; export CUDA_HOME=/usr/local/cuda and PATH.")


def _target_arch() -> str:
    if torch.cuda.is_available():
        maj, min_ = torch.cuda.get_device_capability(0)
        return f"sm_{maj}{min_}"
    return "sm_86"


def parse_ptxas_spills(ptxas_stderr: str) -> Dict[str, int]:
    """Extract worst-case stack frame, spill stores/loads, and register counts from ptxas -v."""
    stack_vals = [int(m) for m in re.findall(r"(\d+)\s+bytes\s+stack\s+frame", ptxas_stderr)]
    spill_s = [int(m) for m in re.findall(r"(\d+)\s+bytes\s+spill\s+stores", ptxas_stderr)]
    spill_l = [int(m) for m in re.findall(r"(\d+)\s+bytes\s+spill\s+loads", ptxas_stderr)]
    regs = [int(m) for m in re.findall(r"Used\s+(\d+)\s+registers", ptxas_stderr)]
    verified = (
        bool(regs)
        and (len(stack_vals) == len(regs))
        and (len(spill_s) == len(regs))
        and (len(spill_l) == len(regs))
    )
    return {
        "max_stack_bytes": max(stack_vals, default=0),
        "max_spill_stores": max(spill_s, default=0),
        "max_spill_loads": max(spill_l, default=0),
        "max_registers": max(regs, default=0),
        "ptxas_verified": verified,
    }


_CACHED_LIB: Optional[ctypes.CDLL] = None
_CACHED_REPORT: Optional[KernelResourceReport] = None


def _find_prebuilt_so(arch: str, expected_so: Path) -> Optional[Path]:
    """Locate a prebuilt CUDA .so matching the current source hash (never random stale hashes)."""
    env_lib = os.environ.get("MOTE_CUDA_LIB")
    if env_lib:
        p = Path(env_lib)
        if p.is_file():
            return p
    if expected_so.is_file():
        return expected_so
    if shutil.which("nvcc") is None:
        src_prebuilt = _CU_PATH.parent / f"libmote_{arch}.so"
        if src_prebuilt.is_file():
            return src_prebuilt
        for cand in (
            _CU_PATH.parent / f"mote_column_moe_{arch}.so",
            _CU_PATH.parent / f"mote_column_moe_{arch.replace('_', '')}.so",
        ):
            if cand.is_file():
                return cand
    return None


def build_and_load_sm86_lib(force_rebuild: bool = False) -> tuple[ctypes.CDLL, KernelResourceReport]:
    """Load prebuilt SM_86 .so when present (no nvcc or .ptxas.log needed), or compile mote_column_moe.cu."""
    global _CACHED_LIB, _CACHED_REPORT
    if _CACHED_LIB is not None and _CACHED_REPORT is not None and not force_rebuild:
        return _CACHED_LIB, _CACHED_REPORT

    arch = _target_arch()
    src_hash = hashlib.sha256(_CU_PATH.read_bytes()).hexdigest()[:12]
    so_path = _BUILD_DIR / f"libmote_{arch}_{src_hash}.so"
    log_path = _BUILD_DIR / f"libmote_{arch}_{src_hash}.ptxas.log"

    prebuilt = None if force_rebuild else _find_prebuilt_so(arch, so_path)
    if prebuilt is not None:
        chosen_so = prebuilt
        cand_log = chosen_so.with_suffix(".ptxas.log")
        ptxas_log = cand_log.read_text(encoding="utf-8") if cand_log.is_file() else ""
    elif force_rebuild or not so_path.is_file() or not log_path.is_file():
        _BUILD_DIR.mkdir(parents=True, exist_ok=True)
        os.chmod(_BUILD_DIR.parent, 0o700)
        os.chmod(_BUILD_DIR, 0o700)
        nvcc = _find_nvcc()
        tmp_so = _BUILD_DIR / f".tmp_{os.getpid()}_{so_path.name}"
        tmp_log = _BUILD_DIR / f".tmp_{os.getpid()}_{log_path.name}"
        cmd = [
            nvcc,
            "-O3",
            f"-arch={arch}",
            "-shared",
            "-Xcompiler",
            "-fPIC",
            "-Xptxas",
            "-v",
            "-DMOTE_STANDALONE_CUBIN",
            str(_CU_PATH),
            "-o",
            str(tmp_so),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        ptxas_log = (proc.stderr or "") + "\n" + (proc.stdout or "")
        if proc.returncode != 0:
            if tmp_so.exists():
                tmp_so.unlink()
            raise RuntimeError(f"nvcc compile failed (rc={proc.returncode}):\n{ptxas_log}")
        tmp_log.write_text(ptxas_log, encoding="utf-8")
        os.replace(tmp_so, so_path)
        os.replace(tmp_log, log_path)
        chosen_so = so_path
    else:
        chosen_so = so_path
        ptxas_log = log_path.read_text(encoding="utf-8")

    stats = parse_ptxas_spills(ptxas_log)
    lib = ctypes.CDLL(str(chosen_so))

    lib.mote_query_max_persisting_l2.argtypes = [ctypes.c_int]
    lib.mote_query_max_persisting_l2.restype = ctypes.c_int

    lib.mote_configure_l2_persist.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.mote_configure_l2_persist.restype = ctypes.c_int

    lib.mote_reset_l2_persist.argtypes = [ctypes.c_int, ctypes.c_void_p]
    lib.mote_reset_l2_persist.restype = ctypes.c_int

    lib.launch_mote_laminar_sparse_step.argtypes = [
        ctypes.c_void_p,  # psi_pool
        ctypes.c_void_p,  # nf4_taps_u32
        ctypes.c_void_p,  # scales_fp16
        ctypes.c_void_p,  # w_out_scale_fp16
        ctypes.c_void_p,  # bf16_overlay
        ctypes.c_void_p,  # omega_pool
        ctypes.c_void_p,  # active_ids
        ctypes.c_void_p,  # col_area_ids
        ctypes.c_void_p,  # col_archetypes
        ctypes.c_void_p,  # col_awake_slots
        ctypes.c_void_p,  # col_ahp_mask
        ctypes.c_void_p,  # areal_ff
        ctypes.c_void_p,  # areal_fb
        ctypes.c_void_p,  # out_phi_mean
        ctypes.c_void_p,  # out_g_plast
        ctypes.c_void_p,  # out_l23_err
        ctypes.c_void_p,  # out_l5_out
        ctypes.c_int,     # device_id
        ctypes.c_int,     # n_motes
        ctypes.c_int,     # max_awake
        ctypes.c_int,     # K_active
        ctypes.c_int,     # steps
        ctypes.c_int,     # ff_stride
        ctypes.c_int,     # fb_stride
        ctypes.c_float,   # dt
        ctypes.c_float,   # gamma
        ctypes.c_float,   # lambda_anc
        ctypes.c_float,   # j_scale
        ctypes.c_float,   # g_pv
        ctypes.c_float,   # g_bac
        ctypes.c_float,   # d_base
        ctypes.c_float,   # wk_kappa
        ctypes.c_float,   # phi_max
        ctypes.c_float,   # gamma_ahp
        ctypes.c_void_p,  # cudaStream_t
    ]
    lib.launch_mote_laminar_sparse_step.restype = ctypes.c_int

    if hasattr(lib, "launch_mote_laminar_sparse_step_v2"):
        lib.launch_mote_laminar_sparse_step_v2.argtypes = [
            ctypes.c_void_p,  # psi_pool_bf16
            ctypes.c_void_p,  # nf4_domega_u32
            ctypes.c_void_p,  # scales_meta_fp16
            ctypes.c_void_p,  # bf16_overlay
            ctypes.c_void_p,  # active_ids
            ctypes.c_void_p,  # col_area_ids
            ctypes.c_void_p,  # col_archetypes
            ctypes.c_void_p,  # col_awake_slots
            ctypes.c_void_p,  # col_ahp_mask
            ctypes.c_void_p,  # areal_ff
            ctypes.c_void_p,  # areal_fb
            ctypes.c_void_p,  # out_phi_mean
            ctypes.c_void_p,  # out_g_plast
            ctypes.c_void_p,  # out_l23_err
            ctypes.c_void_p,  # out_l5_out
            ctypes.c_int,     # device_id
            ctypes.c_int,     # n_motes
            ctypes.c_int,     # max_awake
            ctypes.c_int,     # K_active
            ctypes.c_int,     # steps
            ctypes.c_int,     # ff_stride
            ctypes.c_int,     # fb_stride
            ctypes.c_float,   # dt
            ctypes.c_float,   # gamma
            ctypes.c_float,   # lambda_anc
            ctypes.c_float,   # j_scale
            ctypes.c_float,   # g_pv
            ctypes.c_float,   # g_bac
            ctypes.c_float,   # d_base
            ctypes.c_float,   # wk_kappa
            ctypes.c_float,   # phi_max
            ctypes.c_float,   # gamma_ahp
            ctypes.c_float,   # step_gain
            ctypes.c_int,     # polish_enabled
            ctypes.c_void_p,  # cudaStream_t
        ]
        lib.launch_mote_laminar_sparse_step_v2.restype = ctypes.c_int

    report = KernelResourceReport(
        so_path=str(chosen_so),
        ptxas_log=ptxas_log,
        arch=arch,
        **stats,
    )
    _CACHED_LIB = lib
    _CACHED_REPORT = report
    return lib, report


def _ptr(t: Optional[torch.Tensor]) -> ctypes.c_void_p:
    if t is None:
        return ctypes.c_void_p(0)
    return ctypes.c_void_p(int(t.data_ptr()))


def _stream_ptr(
    stream: Optional[torch.cuda.Stream],
    device: Optional[torch.device] = None,
) -> ctypes.c_void_p:
    if stream is not None:
        return ctypes.c_void_p(int(stream.cuda_stream))
    if torch.cuda.is_available():
        return ctypes.c_void_p(int(torch.cuda.current_stream(device).cuda_stream))
    return ctypes.c_void_p(0)


def _validate_ffi_common(
    *,
    dev: torch.device,
    active_ids: torch.Tensor,
    col_area_ids: torch.Tensor,
    col_archetypes: torch.Tensor,
    col_awake_slots: torch.Tensor,
    col_ahp_mask: torch.Tensor,
    out_phi_mean: torch.Tensor,
    out_g_plast: torch.Tensor,
    out_l23_err: torch.Tensor,
    out_l5_out: torch.Tensor,
    n_motes: int,
) -> int:
    k_active = int(active_ids.numel())
    if k_active <= 0 or active_ids.ndim != 1:
        raise ValueError(f"active_ids must be 1D non-empty, got shape {tuple(active_ids.shape)}.")
    if not (active_ids.is_cuda and active_ids.device == dev and active_ids.is_contiguous() and active_ids.dtype == torch.int32):
        raise ValueError("active_ids must be a contiguous int32 tensor on the target CUDA device.")
    for name, t, dt in (
        ("col_area_ids", col_area_ids, torch.int32),
        ("col_archetypes", col_archetypes, torch.uint8),
        ("col_awake_slots", col_awake_slots, torch.int32),
        ("col_ahp_mask", col_ahp_mask, torch.uint8),
    ):
        if not (t.is_cuda and t.device == dev and t.is_contiguous() and t.dtype == dt and t.ndim == 1 and int(t.shape[0]) >= int(n_motes)):
            raise ValueError(f"{name} must be contiguous {dt} 1D (>= {n_motes}) on {dev}.")
    for name, t, exp_tail in (
        ("out_phi_mean", out_phi_mean, ()),
        ("out_g_plast", out_g_plast, ()),
        ("out_l23_err", out_l23_err, (4,)),
        ("out_l5_out", out_l5_out, (4,)),
    ):
        if not (
            t.is_cuda
            and t.device == dev
            and t.is_contiguous()
            and t.dtype == torch.float32
            and t.shape[1:] == exp_tail
            and int(t.shape[0]) >= k_active
        ):
            raise ValueError(f"{name} must be contiguous float32 with shape (>={k_active}, *{exp_tail}) on {dev}.")
    return k_active


def configure_tier0_l2_persist(
    tier0_buf: torch.Tensor,
    stream: Optional[torch.cuda.Stream] = None,
) -> int:
    lib, _ = build_and_load_sm86_lib()
    dev_idx = tier0_buf.device.index or 0
    return int(
        lib.mote_configure_l2_persist(
            _ptr(tier0_buf),
            ctypes.c_size_t(tier0_buf.numel() * tier0_buf.element_size()),
            int(dev_idx),
            _stream_ptr(stream, tier0_buf.device),
        )
    )


def reset_tier0_l2_persist(
    device_id: int = 0,
    stream: Optional[torch.cuda.Stream] = None,
) -> int:
    lib, _ = build_and_load_sm86_lib()
    dev = torch.device(f"cuda:{int(device_id)}") if torch.cuda.is_available() else None
    return int(lib.mote_reset_l2_persist(int(device_id), _stream_ptr(stream, dev)))


def launch_laminar_sparse_step(
    *,
    psi_pool: torch.Tensor,
    nf4_taps_u32: torch.Tensor,
    scales_fp16: torch.Tensor,
    w_out_scale_fp16: Optional[torch.Tensor],
    bf16_overlay: Optional[torch.Tensor],
    omega_pool: torch.Tensor,
    active_ids: torch.Tensor,
    col_area_ids: torch.Tensor,
    col_archetypes: torch.Tensor,
    col_awake_slots: torch.Tensor,
    col_ahp_mask: torch.Tensor,
    areal_ff: Optional[torch.Tensor],
    areal_fb: Optional[torch.Tensor],
    out_phi_mean: torch.Tensor,
    out_g_plast: torch.Tensor,
    out_l23_err: torch.Tensor,
    out_l5_out: torch.Tensor,
    n_motes: int,
    max_awake: int,
    steps: int = 1,
    ff_stride: int = 64,
    fb_stride: int = 32,
    dt: float = 0.025,
    gamma: float = 0.8,
    lambda_anc: float = 0.35,
    j_scale: float = 0.15,
    g_pv: float = 0.8,
    g_bac: float = 0.45,
    d_base: float = 0.5,
    wk_kappa: float = 0.25,
    phi_max: float = 0.96,
    gamma_ahp: float = 1.2,
    stream: Optional[torch.cuda.Stream] = None,
) -> int:
    if not (psi_pool.is_cuda and psi_pool.is_contiguous() and psi_pool.dtype == torch.float32):
        raise ValueError("psi_pool must be a contiguous CUDA float32 tensor.")
    if tuple(psi_pool.shape) != (int(n_motes), 256, 4):
        raise ValueError(f"Expected psi_pool shape ({n_motes}, 256, 4), got {tuple(psi_pool.shape)}.")
    k_active = _validate_ffi_common(
        dev=psi_pool.device,
        active_ids=active_ids,
        col_area_ids=col_area_ids,
        col_archetypes=col_archetypes,
        col_awake_slots=col_awake_slots,
        col_ahp_mask=col_ahp_mask,
        out_phi_mean=out_phi_mean,
        out_g_plast=out_g_plast,
        out_l23_err=out_l23_err,
        out_l5_out=out_l5_out,
        n_motes=n_motes,
    )
    lib, _ = build_and_load_sm86_lib()
    dev_idx = psi_pool.device.index or 0
    return int(
        lib.launch_mote_laminar_sparse_step(
            _ptr(psi_pool),
            _ptr(nf4_taps_u32),
            _ptr(scales_fp16),
            _ptr(w_out_scale_fp16),
            _ptr(bf16_overlay),
            _ptr(omega_pool),
            _ptr(active_ids),
            _ptr(col_area_ids),
            _ptr(col_archetypes),
            _ptr(col_awake_slots),
            _ptr(col_ahp_mask),
            _ptr(areal_ff),
            _ptr(areal_fb),
            _ptr(out_phi_mean),
            _ptr(out_g_plast),
            _ptr(out_l23_err),
            _ptr(out_l5_out),
            int(dev_idx),
            int(n_motes),
            int(max_awake),
            k_active,
            int(steps),
            int(ff_stride),
            int(fb_stride),
            ctypes.c_float(dt),
            ctypes.c_float(gamma),
            ctypes.c_float(lambda_anc),
            ctypes.c_float(j_scale),
            ctypes.c_float(g_pv),
            ctypes.c_float(g_bac),
            ctypes.c_float(d_base),
            ctypes.c_float(wk_kappa),
            ctypes.c_float(phi_max),
            ctypes.c_float(gamma_ahp),
            _stream_ptr(stream, psi_pool.device),
        )
    )


def launch_laminar_sparse_step_v2(
    *,
    psi_pool_bf16: torch.Tensor,
    nf4_domega_u32: torch.Tensor,
    scales_meta_fp16: torch.Tensor,
    bf16_overlay: Optional[torch.Tensor],
    active_ids: torch.Tensor,
    col_area_ids: torch.Tensor,
    col_archetypes: torch.Tensor,
    col_awake_slots: torch.Tensor,
    col_ahp_mask: torch.Tensor,
    areal_ff: Optional[torch.Tensor],
    areal_fb: Optional[torch.Tensor],
    out_phi_mean: torch.Tensor,
    out_g_plast: torch.Tensor,
    out_l23_err: torch.Tensor,
    out_l5_out: torch.Tensor,
    n_motes: int,
    max_awake: int,
    steps: int = 1,
    ff_stride: Optional[int] = None,
    fb_stride: Optional[int] = None,
    dt: float = 0.025,
    gamma: float = 0.8,
    lambda_anc: float = 0.35,
    j_scale: float = 0.15,
    g_pv: float = 0.8,
    g_bac: float = 0.45,
    d_base: float = 0.5,
    wk_kappa: float = 0.25,
    phi_max: float = 0.96,
    gamma_ahp: float = 1.2,
    step_gain: float = 1.0,
    polish_enabled: bool = True,
    stream: Optional[torch.cuda.Stream] = None,
) -> int:
    """Launch v2 post-FP32 4,096 B active-tile sparse kernel (k_active <= 512, 1-pass FMA polish)."""
    if not (psi_pool_bf16.is_cuda and psi_pool_bf16.is_contiguous() and psi_pool_bf16.dtype == torch.bfloat16):
        raise ValueError("psi_pool_bf16 must be a contiguous CUDA bfloat16 tensor.")
    if tuple(psi_pool_bf16.shape) != (int(n_motes), 256, 4):
        raise ValueError(f"Expected psi_pool_bf16 shape ({n_motes}, 256, 4), got {tuple(psi_pool_bf16.shape)}.")
    if not (nf4_domega_u32.is_cuda and nf4_domega_u32.is_contiguous() and nf4_domega_u32.dtype == torch.int32):
        raise ValueError("nf4_domega_u32 must be a contiguous CUDA int32 tensor.")
    if tuple(nf4_domega_u32.shape) != (int(n_motes), 256):
        raise ValueError(f"Expected nf4_domega_u32 shape ({n_motes}, 256), got {tuple(nf4_domega_u32.shape)}.")
    if not (scales_meta_fp16.is_cuda and scales_meta_fp16.is_contiguous() and scales_meta_fp16.dtype == torch.float16):
        raise ValueError("scales_meta_fp16 must be a contiguous CUDA float16 tensor.")
    if tuple(scales_meta_fp16.shape) != (int(n_motes), 512):
        raise ValueError(f"Expected scales_meta_fp16 shape ({n_motes}, 512), got {tuple(scales_meta_fp16.shape)}.")
    k_active = _validate_ffi_common(
        dev=psi_pool_bf16.device,
        active_ids=active_ids,
        col_area_ids=col_area_ids,
        col_archetypes=col_archetypes,
        col_awake_slots=col_awake_slots,
        col_ahp_mask=col_ahp_mask,
        out_phi_mean=out_phi_mean,
        out_g_plast=out_g_plast,
        out_l23_err=out_l23_err,
        out_l5_out=out_l5_out,
        n_motes=n_motes,
    )
    ff_st = int(areal_ff.shape[1]) if (ff_stride is None and areal_ff is not None) else int(ff_stride or 64)
    fb_st = int(areal_fb.shape[1]) if (fb_stride is None and areal_fb is not None) else int(fb_stride or 32)
    lib, _ = build_and_load_sm86_lib()
    if not hasattr(lib, "launch_mote_laminar_sparse_step_v2"):
        raise RuntimeError("Loaded CUDA library does not export launch_mote_laminar_sparse_step_v2.")
    dev_idx = psi_pool_bf16.device.index or 0
    return int(
        lib.launch_mote_laminar_sparse_step_v2(
            _ptr(psi_pool_bf16),
            _ptr(nf4_domega_u32),
            _ptr(scales_meta_fp16),
            _ptr(bf16_overlay),
            _ptr(active_ids),
            _ptr(col_area_ids),
            _ptr(col_archetypes),
            _ptr(col_awake_slots),
            _ptr(col_ahp_mask),
            _ptr(areal_ff),
            _ptr(areal_fb),
            _ptr(out_phi_mean),
            _ptr(out_g_plast),
            _ptr(out_l23_err),
            _ptr(out_l5_out),
            int(dev_idx),
            int(n_motes),
            int(max_awake),
            k_active,
            int(steps),
            ff_st,
            fb_st,
            ctypes.c_float(dt),
            ctypes.c_float(gamma),
            ctypes.c_float(lambda_anc),
            ctypes.c_float(j_scale),
            ctypes.c_float(g_pv),
            ctypes.c_float(g_bac),
            ctypes.c_float(d_base),
            ctypes.c_float(wk_kappa),
            ctypes.c_float(phi_max),
            ctypes.c_float(gamma_ahp),
            ctypes.c_float(step_gain),
            int(1 if polish_enabled else 0),
            _stream_ptr(stream, psi_pool_bf16.device),
        )
    )


def build_prebuilt_sm86_so(out_path: Optional[Path] = None) -> tuple[Path, KernelResourceReport]:
    """Compile `mote_column_moe_sm86.so` (zero-spill verified) for distribution to PC #2."""
    _, report = build_and_load_sm86_lib(force_rebuild=True)
    target = Path(out_path) if out_path is not None else (_BUILD_DIR / "mote_column_moe_sm86.so")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(report.so_path, target)
    src_log = Path(report.so_path).with_suffix(".ptxas.log")
    if src_log.is_file():
        shutil.copy2(src_log, target.with_suffix(".ptxas.log"))
    return target, report
