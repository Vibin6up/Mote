# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""CLI boot entrypoint for Mote (`python3 -m mote hr-daemon` / `python3 -m mote awake`)."""

from __future__ import annotations

import argparse
import math
import signal
import sys
import time
from pathlib import Path
from typing import List, Optional

import torch

from mote.brain_checkpoint import BrainCheckpointManager
from mote.column_spec import (
    MOTE_ACTIVE_BYTES,
    MOTE_V2_ACTIVE_BYTES,
    TILE_FORMAT_V1,
    VALID_TILE_FORMATS,
    SensoryVocalCradleSpec,
    ToriSeedConfig,
    VocalTractPlantSpec,
)
from mote.dream_node import BlindEvalProbe, ShadowDreamVerifierNode
from mote.live_devices import PipeWireDuplexAudioAdapter, V4L2CameraAdapter
from mote.observatory import ToriBrainObservatory
from mote.phase1_cluster import (
    Phase1BilateralClusterRunner,
    Phase1ClusterConfig,
    RightHemisphereCompanionService,
)
from mote.tori import ToriMind
from mote.zpd_curriculum import (
    UniversalZPDCurriculumScheduler,
    ZPDCartridgeManifest,
    build_tier_a_seed_spine,
    load_tier_b_pinned_mount,
    load_zpd_manifest_file,
)


def _parse_tier_b_mount(spec_str: str) -> tuple[str, str, str]:
    """Parse `spec_id:path:sha256` without breaking on extra colons in paths."""
    parts = spec_str.split(":")
    if len(parts) < 3:
        raise ValueError(f"Expected --tier-b-mount in format spec_id:path:sha256, got {spec_str!r}.")
    spec_id = parts[0].strip()
    sha256 = parts[-1].strip()
    mount_path = ":".join(parts[1:-1]).strip()
    if not spec_id or not mount_path or not sha256:
        raise ValueError(f"Invalid empty component in --tier-b-mount: {spec_str!r}.")
    return spec_id, mount_path, sha256


def _load_zpd_scheduler(
    manifest_path: str = "",
    tier_b_mounts: Optional[List[str]] = None,
) -> UniversalZPDCurriculumScheduler:
    manifests: List[ZPDCartridgeManifest] = []
    if manifest_path:
        manifests.append(load_zpd_manifest_file(manifest_path))
    else:
        manifests.append(build_tier_a_seed_spine())
    for raw_mount in tier_b_mounts or []:
        spec_id, mpath, expected_sha = _parse_tier_b_mount(raw_mount)
        manifests.append(load_tier_b_pinned_mount(spec_id, mpath, expected_sha))
    sched = UniversalZPDCurriculumScheduler(manifests)
    sched.validate_all_licenses()
    return sched


def _cmd_zpd_validate(args: argparse.Namespace) -> int:
    sched = _load_zpd_scheduler(args.zpd_manifest, args.tier_b_mount)
    summary = sched.validate_all_licenses()
    frontier_ids = [n.node_id for n in sched.frontier()[:5]]
    print(
        f"[mote zpd-validate] OK nodes={summary['node_count']} "
        f"tier_a_schemas={summary['tier_a_schemas_registered']} "
        f"tier_b_specs={summary['tier_b_specs_registered']} "
        f"frontier={frontier_ids}"
    )
    return 0


def _cmd_scale_bench(args: argparse.Namespace) -> int:
    from mote.scale_bench import format_five_rung_report, run_five_rung_scale_benchmark

    dev = _resolve_device(args.device)
    res = run_five_rung_scale_benchmark(device=dev, dma_iters=int(args.dma_iters))
    print(format_five_rung_report(res))
    return 0


def _cmd_full_audit(args: argparse.Namespace) -> int:
    from mote.full_audit import format_full_audit_report, run_full_mote_audit

    res = run_full_mote_audit(
        device=args.device,
        quick=bool(args.quick),
        mode=getattr(args, "mode", "standard"),
    )
    print(format_full_audit_report(res))
    return 0 if bool(res.get("ok", False)) else 1


def compute_dynamic_pool_motes(
    *,
    device: str,
    reserve_gib: float = 3.5,
    min_motes: int = 256,
    max_motes: Optional[int] = None,
    tile_format: Optional[str] = None,
) -> int:
    """Size hot VRAM Mote column pool dynamically from `torch.cuda.mem_get_info()`."""
    fmt = tile_format or ToriSeedConfig().column_spec.tile_format
    per_mote_bytes = 6_176 if fmt == TILE_FORMAT_V1 else 4_128
    fixed_overhead_b = 128 * 1024 * 1024
    eff_max = (2_621_440 if fmt == TILE_FORMAT_V1 else 5_242_880) if max_motes is None else int(max_motes)
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return int(min_motes)
    dev_idx = int(device.split(":")[1]) if ":" in device else 0
    free_b, _ = torch.cuda.mem_get_info(dev_idx)
    usable_b = max(0, int(free_b) - int(float(reserve_gib) * (1024 ** 3)) - fixed_overhead_b)
    motes = usable_b // per_mote_bytes
    return int(max(min_motes, min(eff_max, motes)))


def _resolve_device(arg: str) -> str:
    if arg == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return str(arg)


def _cmd_hr_daemon(args: argparse.Namespace) -> int:
    dev = _resolve_device(args.device)
    tile_fmt = args.tile_format or None
    n_motes = (
        compute_dynamic_pool_motes(device=dev, reserve_gib=args.vram_reserve_gib, tile_format=tile_fmt)
        if args.motes == "auto"
        else max(64, int(args.motes))
    )
    cfg = Phase1ClusterConfig(
        ch0_host_hr=args.bind_ch0,
        ch1_host_hr=args.bind_ch1,
        ch0_port=int(args.port0),
        ch1_port=int(args.port1),
        link_gbps=float(args.link_gbps),
    )
    svc = RightHemisphereCompanionService(
        cfg,
        pool_capacity_motes=n_motes,
        device=dev,
        persistent_daemon=True,
        tile_format=tile_fmt,
    )
    p0, p1 = svc.start_background()
    print(f"[mote hr-daemon] listening ch0={args.bind_ch0}:{p0} ch1={args.bind_ch1}:{p1} device={dev} motes={n_motes}")

    stop = False

    def _on_sig(_signum: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)
    try:
        while not stop:
            time.sleep(0.25)
    finally:
        svc.stop()
        print(f"[mote hr-daemon] stopped cleanly (ticks_served={svc.ticks_served} sessions={svc.sessions_served})")
    return 0


def _cmd_awake(args: argparse.Namespace) -> int:
    dev = _resolve_device(args.device)
    tile_fmt = args.tile_format or None
    n_motes = (
        compute_dynamic_pool_motes(device=dev, reserve_gib=args.vram_reserve_gib, tile_format=tile_fmt)
        if args.motes == "auto"
        else max(256, int(args.motes))
    )
    cfg = ToriSeedConfig(
        cradle=SensoryVocalCradleSpec(
            vocal_plant=VocalTractPlantSpec(active_backend="kelly_lochbaum_1d_v2")
        )
    )
    zpd_sched: Optional[UniversalZPDCurriculumScheduler] = None
    if args.zpd_manifest or args.tier_b_mount:
        zpd_sched = _load_zpd_scheduler(args.zpd_manifest, args.tier_b_mount)
        print(
            f"[mote awake] ZPD curriculum loaded nodes={len(zpd_sched.nodes)} "
            f"initial_frontier={[n.node_id for n in zpd_sched.frontier()[:3]]}"
        )
    ckpt_dir = Path(args.ckpt_dir) if args.ckpt_dir else None
    tori = ToriMind(
        cfg=cfg,
        pool_capacity_motes=n_motes,
        device=dev,
        store_dir=ckpt_dir,
        tile_format=(args.tile_format or None),
        enable_full_puzzle=bool(args.enable_full_puzzle),
    )
    tori.assign_canonical_64_areas()
    tori.zpd_sched = zpd_sched
    if int(getattr(args, "cerebellum_cells", 0)) > 0:
        from mote.cerebellum_4claw import CEREBELLUM_MODE_SPARSE_TERNARY_6BIT, MarrAlbus4ClawCerebellum

        tori.attach_cerebellum(
            MarrAlbus4ClawCerebellum(
                n_cells=int(args.cerebellum_cells),
                cerebellum_mode=CEREBELLUM_MODE_SPARSE_TERNARY_6BIT,
                device="cpu",
            )
        )
    if int(getattr(args, "warm_motes", 0)) > 0:
        from mote.slab_pager import MultiTierSlabPager

        w_cap = max(n_motes, int(args.warm_motes))
        tori.attach_slab_pager(
            MultiTierSlabPager(
                tori.pool,
                max_virtual_motes=w_cap,
                warm_ram_capacity_motes=w_cap,
                cold_store=tori.store,
            )
        )

    ckpt_mgr: Optional[BrainCheckpointManager] = None
    if ckpt_dir is not None:
        ckpt_mgr = BrainCheckpointManager(ckpt_dir)
        try:
            info = ckpt_mgr.load_latest_checkpoint(tori)
            print(f"[mote awake] resumed checkpoint epoch={info['epoch']} wall_gap_s={info['wall_gap_s']:.1f}")
        except FileNotFoundError:
            print("[mote awake] starting fresh neonatal seed (no prior checkpoint)")

    hr_cfg = Phase1ClusterConfig(
        ch0_host_hr=args.hr_ch0,
        ch1_host_hr=args.hr_ch1,
        ch0_port=int(args.port0),
        ch1_port=int(args.port1),
        link_gbps=float(args.link_gbps),
    )
    runner = Phase1BilateralClusterRunner(tori, hr_cfg)
    connected = runner.connect_or_fallback()
    if connected:
        runner.sync_fano_frame()
        print(f"[mote awake] connected to H_R companion ({runner.fabric.host}:{hr_cfg.ch0_port})")
    else:
        print("[mote awake] single-PC fallback active (H_R companion unreachable)")

    audio = PipeWireDuplexAudioAdapter(mode=args.audio, enable_software_aec=True)
    cam = V4L2CameraAdapter(mode=args.camera, device_path=args.camera_device)
    obs = ToriBrainObservatory()
    dream = ShadowDreamVerifierNode()
    period_s = 1.0 / max(1.0, float(args.hz))
    max_ticks = int(args.ticks)
    stop = False

    def _on_sig(_signum: int, _frame: object) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)
    last_summary = None
    try:
        t_idx = 0
        while not stop and (max_ticks <= 0 or t_idx < max_ticks):
            t0 = time.monotonic()
            t_idx += 1
            mic_pcm = audio.read_mic_frame()
            rgb, cam_q = cam.read_frame(tick=t_idx)
            want_spk, voc_cmd = tori.plan_executive_vocal_intent(getattr(args, "vocal_policy", "autonomous"))
            last_summary = runner.step_cluster_tick(
                aec_mic_pcm=mic_pcm,
                camera_rgb=rgb if float(rgb.abs().sum().item()) > 0.0 else None,
                want_to_speak=want_spk,
                vocal_cmd_12=voc_cmd,
                dt=period_s,
            )
            if cam_q is not None:
                last_summary.questions.append(cam_q)
            audio.write_speaker_frame(last_summary.report.speaker_pcm)

            if last_summary.report.bilateral.neuromod.recommended_mode == "REST_CONSOLIDATE":
                # Use strictly disjoint holdout probes reserved during world-echo verification
                dream_probes = list(tori.holdout_probes)
                if dream_probes:
                    dream.run_sleep_cycle(tori, replay_episodes=[], blind_probes=dream_probes)

            if zpd_sched is not None:
                front = zpd_sched.frontier()
                if front:
                    lp_raw = float(last_summary.report.bilateral.neuromod.learning_progress)
                    lp_cur = max(0.0, lp_raw) if math.isfinite(lp_raw) else 0.0
                    zpd_sched.update_lp(front[0].node_id, lp_cur)

            if args.report_every > 0 and (t_idx % int(args.report_every)) == 0:
                snap = obs.capture_snapshot(
                    tori,
                    last_report=last_summary.report,
                    cluster_runner=runner,
                    zpd_remaining_nodes=(zpd_sched.remaining_count if zpd_sched is not None else 0),
                )
                print(obs.render_ascii_dashboard(snap))

            elapsed = time.monotonic() - t0
            if elapsed < period_s:
                time.sleep(period_s - elapsed)
    finally:
        if ckpt_mgr is not None:
            tick_clean = (
                getattr(tori, "_in_flight_tick", None) is None
                and int(tori.tick) == int(tori.clock.tick_count)
                and getattr(tori.witness_ledger, "_pending_tick", None) is None
            )
            if tick_clean:
                try:
                    sb = ckpt_mgr.save_checkpoint(tori, allow_sleep_transition=True)
                    print(f"[mote awake] saved 0600 checkpoint epoch={sb['epoch']} root={sb['merkle_root'][:12]}")
                except Exception as exc:
                    print(f"[mote awake] skipped checkpoint save on exit: {exc}")
            else:
                print(
                    f"[mote awake] refused torn checkpoint save "
                    f"(tick={tori.tick}, clock={tori.clock.tick_count}, "
                    f"pending={getattr(tori.witness_ledger, '_pending_tick', None)})"
                )
        audio.close()
        cam.close()
        runner.close()
        tori.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python3 -m mote", description="Mote/Tori Phase-1 runtime CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_hr = sub.add_parser("hr-daemon", help="Run PC #2 H_R companion daemon (fixed ports 29500/29501)")
    p_hr.add_argument("--bind-ch0", default="0.0.0.0")
    p_hr.add_argument("--bind-ch1", default="0.0.0.0")
    p_hr.add_argument("--port0", type=int, default=29_500)
    p_hr.add_argument("--port1", type=int, default=29_501)
    p_hr.add_argument("--link-gbps", type=float, default=5.0)
    p_hr.add_argument("--device", default="auto")
    p_hr.add_argument("--vram-reserve-gib", type=float, default=3.5)
    p_hr.add_argument("--motes", default="auto")
    p_hr.add_argument(
        "--tile-format",
        choices=VALID_TILE_FORMATS,
        default="",
        help="Optional active tile format override (defaults to ToriSeedConfig default)",
    )
    p_hr.set_defaults(func=_cmd_hr_daemon)

    p_aw = sub.add_parser("awake", help="Run PC #1 Tori awake 40 Hz executive loop")
    p_aw.add_argument("--hr-ch0", default="10.10.10.2")
    p_aw.add_argument("--hr-ch1", default="192.168.4.49")
    p_aw.add_argument("--port0", type=int, default=29_500)
    p_aw.add_argument("--port1", type=int, default=29_501)
    p_aw.add_argument("--link-gbps", type=float, default=5.0)
    p_aw.add_argument("--device", default="auto")
    p_aw.add_argument("--vram-reserve-gib", type=float, default=3.5)
    p_aw.add_argument("--motes", default="auto")
    p_aw.add_argument("--audio", choices=("synthetic", "pipewire"), default="synthetic")
    p_aw.add_argument("--camera", choices=("synthetic", "v4l2"), default="synthetic")
    p_aw.add_argument("--camera-device", default="/dev/video0")
    p_aw.add_argument("--ckpt-dir", default="")
    p_aw.add_argument("--ticks", type=int, default=0, help="0 runs continuously until SIGINT/SIGTERM")
    p_aw.add_argument("--hz", type=float, default=40.0)
    p_aw.add_argument("--report-every", type=int, default=40)
    p_aw.add_argument("--zpd-manifest", default="", help="Optional path to compiled Tier-A ZPD JSON manifest")
    p_aw.add_argument(
        "--tier-b-mount",
        action="append",
        default=[],
        help="Optional external read-only SHA-256-pinned Tier-B mount (spec_id:path:sha256)",
    )
    p_aw.add_argument(
        "--tile-format",
        choices=VALID_TILE_FORMATS,
        default="",
        help="Optional active tile format override (defaults to ToriSeedConfig default)",
    )
    p_aw.add_argument(
        "--enable-full-puzzle",
        action="store_true",
        help="Enable integrated Claustrum S^4/Delta_5 cubature, 3D laminar vorticity & full-puzzle hooks",
    )
    p_aw.add_argument(
        "--vocal-policy",
        choices=("autonomous", "imitate", "silent"),
        default="autonomous",
        help="Vocalization policy with physiological 7.5 s child single-breath reservoir",
    )
    p_aw.add_argument(
        "--cerebellum-cells",
        type=int,
        default=1_048_576,
        help="Attached 6-bit Marr-Albus cerebellum cell count (0 disables)",
    )
    p_aw.add_argument(
        "--warm-motes",
        type=int,
        default=0,
        help="Optional warm DDR MultiTierSlabPager capacity in Motes (0 disables)",
    )
    p_aw.set_defaults(func=_cmd_awake)

    p_zpd = sub.add_parser("zpd-validate", help="Validate ZPD manifest licenses, Tarjan SCC acyclicity & Tier-B pins")
    p_zpd.add_argument("--zpd-manifest", default="", help="Optional Tier-A ZPD JSON manifest (defaults to seed spine)")
    p_zpd.add_argument(
        "--tier-b-mount",
        action="append",
        default=[],
        help="Optional external read-only SHA-256-pinned Tier-B mount (spec_id:path:sha256)",
    )
    p_zpd.set_defaults(func=_cmd_zpd_validate)

    p_sb = sub.add_parser("scale-bench", help="Run live 5-rung Whole-Brain Substrate 1.0 hardware scale benchmark")
    p_sb.add_argument("--device", default="auto")
    p_sb.add_argument("--dma-iters", type=int, default=8)
    p_sb.set_defaults(func=_cmd_scale_bench)

    p_fa = sub.add_parser("full-audit", help="Run unified Mote v1.3.0 subsystem, codec, Lean & live GPU audit")
    p_fa.add_argument("--device", default="auto")
    p_fa.add_argument("--quick", action="store_true", help="Skip heavy DMA/full-size sweeps for fast CI checks")
    p_fa.add_argument("--mode", choices=("standard", "deployment"), default="standard")
    p_fa.set_defaults(func=_cmd_full_audit)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
