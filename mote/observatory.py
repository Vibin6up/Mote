# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Real-time lock-free 64-area Tori Brain Observatory & neonatal smoke benchmark (Sprint B5)."""

from __future__ import annotations

import statistics
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import torch

from mote.column_engine import classify_area_phase_portrait
from mote.connectome_64 import CANONICAL_64_AREAS
from mote.dream_node import BlindEvalProbe, DreamReplayEpisode, ShadowDreamVerifierNode
from mote.io_cradle import SourceTag
from mote.phase1_cluster import (
    Phase1BilateralClusterRunner,
    Phase1ClusterConfig,
    RightHemisphereCompanionService,
)
from mote.tori import ToriAwakeTickReport, ToriMind
from mote.vocal_waveguide import CANONICAL_PHONEME_GESTURES_12DOF, VocalBabblingCurriculum


@dataclass(frozen=True)
class AreaTelemetryEntry:
    area_idx: int
    name: str
    hierarchy: int
    active_motes: int
    ff_energy: float
    fb_energy: float
    phase_portrait: str
    pnn_maturity: float
    myelin_in_mean: float
    opal_d1: float
    opal_d2: float
    stn_brake: float


@dataclass(frozen=True)
class ObservatorySnapshot:
    tick: int
    tau_ext_s: float
    tau_int_s: float
    current_day: float
    subsystems_live: int
    awake_motes: int
    quiescent_motes: int
    sigma_bilat: float
    orthant_count: int
    helmholtz_consonance: float
    helmholtz_dissonance: float
    drive_potential: float
    sleep_adenosine: float
    futility_astro: float
    energy_hunger: float
    synaptic_thirst: float
    epistemic_debt_v: float
    verified_words: int
    known_entities: int
    awake_nvme_writes: int
    fallback_single_pc: bool
    median_ch0_rtt_ms: float
    areas: List[AreaTelemetryEntry]
    lee_yang_parity_gap: float = 0.0
    chartres_shell_idx: int = 0
    witness_norm_sq: float = 0.0
    zpd_remaining_nodes: int = 0


class ToriBrainObservatory:
    """Lock-free telemetry snapshotter over all 64 areas & bilateral CallosumSeqLock."""

    def capture_snapshot(
        self,
        tori: ToriMind,
        *,
        last_report: Optional[ToriAwakeTickReport] = None,
        pager: Optional[object] = None,
        cluster_runner: Optional[Phase1BilateralClusterRunner] = None,
        zpd_remaining_nodes: int = 0,
    ) -> ObservatorySnapshot:
        # Lock-free read of 64 B CallosumSeqLock (zero cuda.synchronize host stalls!)
        snap_cl = tori.bilateral.seqlock.read_watch()
        if snap_cl is None and last_report is not None:
            snap_cl = last_report.bilateral.snapshot

        sigma = float(snap_cl.sigma_bilat) if snap_cl is not None else 0.0
        ocount = int(snap_cl.orthant_count) if snap_cl is not None else 0
        e_cons = float(snap_cl.helmholtz_consonance) if snap_cl is not None else 1.0
        e_diss = float(snap_cl.helmholtz_dissonance) if snap_cl is not None else 0.0

        # Snapshot Tier-0 white-matter and cavity energies without mutating brain state
        conn = tori.connectome
        cav = tori.control_plane.areal_cavities.detach().float().cpu()
        ff_e = (cav[0, :, :64, :] ** 2).sum(dim=-1).mean(dim=-1).tolist()
        fb_e = (cav[1, :, :32, :] ** 2).sum(dim=-1).mean(dim=-1).tolist()
        pnn = conn.pnn_maturity_fp16.detach().float().cpu().tolist()
        mask = conn.structural_mask_bool.detach().float().cpu()
        myelin = conn.myelin_gain_fp16.detach().float().cpu()
        m_counts = mask.sum(dim=1).clamp_min(1.0)
        m_mean = ((myelin * mask).sum(dim=1) / m_counts).tolist()
        td = tori.control_plane.area_trace_det.detach().float().cpu()
        d1 = tori.bilateral.opal.d1_go.detach().float().cpu().tolist()
        d2 = tori.bilateral.opal.d2_nogo.detach().float().cpu().tolist()
        stn = tori.bilateral.opal.stn_brake.detach().float().cpu().tolist()
        if pager is not None and hasattr(pager, "vram_owner"):
            occ = (pager.vram_owner >= 0).nonzero(as_tuple=False).reshape(-1)  # type: ignore[attr-defined]
            area_ids = tori.pool.col_area_ids[occ.to(tori.pool.col_area_ids.device)].detach().cpu().long()
        else:
            awake_cids = [
                cid for cid, r in tori.growth.records.items() if r.is_awake and 0 <= cid < tori.pool.n_motes
            ]
            if awake_cids:
                idx_t = torch.tensor(awake_cids, dtype=torch.long, device=tori.pool.col_area_ids.device)
                area_ids = tori.pool.col_area_ids[idx_t].detach().cpu().long()
            else:
                area_ids = torch.zeros((0,), dtype=torch.long)
        counts_64 = torch.bincount(area_ids.clamp(0, 63), minlength=64).tolist()

        entries: List[AreaTelemetryEntry] = []
        for spec in CANONICAL_64_AREAS:
            i = spec.area_idx
            regime = classify_area_phase_portrait(float(td[i, 0].item()), float(td[i, 1].item()))
            entries.append(
                AreaTelemetryEntry(
                    area_idx=i,
                    name=spec.name,
                    hierarchy=spec.hierarchy,
                    active_motes=int(counts_64[i]),
                    ff_energy=float(ff_e[i]),
                    fb_energy=float(fb_e[i]),
                    phase_portrait=regime.value if hasattr(regime, "value") else str(regime),
                    pnn_maturity=float(pnn[i]),
                    myelin_in_mean=float(m_mean[i]),
                    opal_d1=float(d1[i]),
                    opal_d2=float(d2[i]),
                    stn_brake=float(stn[i]),
                )
            )

        hs = tori.bilateral.homeostat.state
        sub_live = sum(1 for ok in tori.subsystem_status().values() if ok)
        quiescent = tori.growth.quiescent_count
        if pager is not None and hasattr(pager, "residency_summary"):
            rs = pager.residency_summary()
            quiescent = int(rs.get("warm_resident", 0)) + int(rs.get("cold_resident", 0))

        med_rtt = 0.0
        fb_single = True
        if cluster_runner is not None:
            fb_single = bool(cluster_runner.fallback_single_pc)
            if cluster_runner.ch0_rtts_ms:
                med_rtt = float(statistics.median(cluster_runner.ch0_rtts_ms))

        return ObservatorySnapshot(
            tick=int(tori.tick),
            tau_ext_s=float(tori.clock.tau_ext),
            tau_int_s=float(tori.clock.tau_int),
            current_day=float(tori.clock.current_day),
            subsystems_live=sub_live,
            awake_motes=int(tori.growth.awake_count),
            quiescent_motes=int(quiescent),
            sigma_bilat=sigma,
            orthant_count=ocount,
            helmholtz_consonance=e_cons,
            helmholtz_dissonance=e_diss,
            drive_potential=float(hs.last_drive_potential),
            sleep_adenosine=float(hs.sleep_adenosine),
            futility_astro=float(hs.futility_astro),
            energy_hunger=float(hs.energy_hunger),
            synaptic_thirst=float(hs.synaptic_thirst),
            epistemic_debt_v=float(hs.epistemic_debt_v),
            verified_words=len(tori.lexicon.verified_lexicon),
            known_entities=len(tori.entities.entities),
            awake_nvme_writes=int(tori.store.awake_write_count),
            fallback_single_pc=fb_single,
            median_ch0_rtt_ms=med_rtt,
            areas=entries,
            lee_yang_parity_gap=float(last_report.lee_yang_parity_gap) if last_report is not None else 0.0,
            chartres_shell_idx=int(last_report.chartres_shell_idx) if last_report is not None else int(getattr(tori, "_chartres_node", 0)),
            witness_norm_sq=float(last_report.witness_norm_sq) if last_report is not None else 0.0,
            zpd_remaining_nodes=int(zpd_remaining_nodes),
        )

    @staticmethod
    def to_json_dict(snap: ObservatorySnapshot) -> Dict[str, object]:
        return asdict(snap)

    @staticmethod
    def render_ascii_dashboard(snap: ObservatorySnapshot) -> str:
        lines = [
            f"=== Tori Brain Observatory (Tick {snap.tick} | Day {snap.current_day:.4f}) ===",
            (
                f"Subsystems: {snap.subsystems_live}/8 | Motes awake/quiescent: "
                f"{snap.awake_motes}/{snap.quiescent_motes} | Awake NVMe writes: {snap.awake_nvme_writes}"
            ),
            (
                f"Callosum: Sigma_bilat={snap.sigma_bilat:.4f} | Orthants={snap.orthant_count}/16 | "
                f"Helmholtz cons/diss={snap.helmholtz_consonance:.3f}/{snap.helmholtz_dissonance:.3f}"
            ),
            (
                f"Cluster: single_pc_fallback={snap.fallback_single_pc} | "
                f"median_Ch0_RTT={snap.median_ch0_rtt_ms:.3f} ms | "
                f"Words={snap.verified_words} | Entities={snap.known_entities}"
            ),
            (
                f"Drives: U={snap.drive_potential:.3f} | hunger={snap.energy_hunger:.2f} | "
                f"thirst={snap.synaptic_thirst:.2f} | sleep={snap.sleep_adenosine:.2f} | "
                f"futility={snap.futility_astro:.2f} | debt_V={snap.epistemic_debt_v:.3f}"
            ),
            "Active Areas (top 8 by FF energy):",
        ]
        top = sorted(snap.areas, key=lambda a: a.ff_energy + a.fb_energy, reverse=True)[:8]
        for a in top:
            lines.append(
                f"  [{a.area_idx:02d}] {a.name:<20s} H{a.hierarchy} "
                f"FF={a.ff_energy:.4f} FB={a.fb_energy:.4f} PNN={a.pnn_maturity:.3f} "
                f"myelin={a.myelin_in_mean:.2f} ({a.phase_portrait})"
            )
        return "\n".join(lines)


def run_neonatal_to_first_words_smoke_benchmark(*, seed: int = 2026) -> Dict[str, object]:
    """Run an ephemeral end-to-end neonatal -> babbling -> first-words -> sleep smoke check.

    Leaves zero saved brain weights or persistent checkpoint files on disk.
    """
    from mote.column_spec import SensoryVocalCradleSpec, ToriSeedConfig, VocalTractPlantSpec

    cfg = ToriSeedConfig(
        cradle=SensoryVocalCradleSpec(
            vocal_plant=VocalTractPlantSpec(active_backend="kelly_lochbaum_1d_v2")
        )
    )
    tori = ToriMind(cfg=cfg, pool_capacity_motes=256, device="cpu")
    tori.assign_canonical_64_areas()

    hr_cfg = Phase1ClusterConfig.for_loopback_test()
    companion = RightHemisphereCompanionService(hr_cfg, pool_capacity_motes=64, device="cpu")
    p0, p1 = companion.start_background()
    runner = Phase1BilateralClusterRunner(tori, hr_cfg)
    obs = ToriBrainObservatory()
    try:
        # 1. Newborn zero-knowledge baseline
        assert len(tori.lexicon.verified_lexicon) == 0
        assert len(tori.entities.entities) == 0

        # 2. Connect H_L <-> H_R & run 96 B Fano 3->7 frame sync
        connected = runner.connect_or_fallback(p0, p1)
        fano = runner.sync_fano_frame()

        # 3. Run 6 bilateral 40 Hz ticks
        last_sum = None
        for t in range(6):
            last_sum = runner.step_cluster_tick(want_to_speak=(t == 2), vocal_cmd_12=CANONICAL_PHONEME_GESTURES_12DOF["a"])

        # 4. Self-supervised 22 ms-sidetone babbling error reduction (ephemeral controller)
        babble = VocalBabblingCurriculum(seed=seed)
        bab_errs = []
        for _ in range(18):
            br = babble.run_babble_step(CANONICAL_PHONEME_GESTURES_12DOF["a"], g_spk=True)
            if br.forward_error > 0.0:
                bab_errs.append(br.forward_error)

        # 5. Enroll caregiver EntityID & cross-situational Omega first-word grounding
        gen = torch.Generator(device="cpu").manual_seed(seed)
        v_cg = torch.randn((128,), generator=gen)
        f_cg = torch.randn((128,), generator=gen)
        eid, _, _ = tori.observe_person("caregiver_smoke", voice_cue=v_cg, face_cue=f_cg, bond_delta=5.5)

        apple_v = torch.randn((128,), generator=gen)
        cup_v = torch.randn((128,), generator=gen)
        ball_v = torch.randn((128,), generator=gen)
        tori.lexicon.observe_utterance_scene("apple", {"apple": apple_v, "cup": cup_v}, holon=tori.holon)
        tori.lexicon.observe_utterance_scene("apple", {"apple": apple_v, "ball": ball_v}, holon=tori.holon)
        tag_w, ref_w = tori.lexicon.observe_utterance_scene(
            "apple", {"apple": apple_v, "cup": cup_v}, holon=tori.holon
        )

        # 6. Quiet-room DMN hypothesis -> world-echo verification
        r_dmn = tori.step_awake_tick(aec_mic_pcm=None, camera_rgb=None, want_to_speak=False)
        echo_ok = False
        if r_dmn.dmn_hypothesis_id is not None:
            pred = tori.hypothesis_buffer[r_dmn.dmn_hypothesis_id].pred_vec.clone()
            echo_ok, _ = tori.verify_hypothesis_with_world_echo(r_dmn.dmn_hypothesis_id, pred)

        # 7. Shadow NREM dream consolidation with disjoint blind evaluation
        # Seed one previously verified held-out memory so the blind evaluator verifies non-regression.
        probe_k = torch.randn((128,), generator=gen)
        probe_v = torch.randn((128,), generator=gen)
        tori.holon.write_verified_episode("heldout_base", probe_k, probe_v, source_tag=SourceTag.VERIFIED.value)
        replay = [
            DreamReplayEpisode("r1", torch.randn((128,), generator=gen), torch.randn((128,), generator=gen)),
            DreamReplayEpisode("r2", torch.randn((128,), generator=gen), torch.randn((128,), generator=gen)),
        ]
        probes = [BlindEvalProbe("p1", probe_k, probe_v)]
        sleep_rep = ShadowDreamVerifierNode().run_sleep_cycle(tori, replay_episodes=replay, blind_probes=probes)

        # 8. Capture 64-area Observatory snapshot
        snap = obs.capture_snapshot(
            tori,
            last_report=last_sum.report if last_sum is not None else None,
            cluster_runner=runner,
        )
        return {
            "connected_hr": connected,
            "fano_synced": bool(fano.get("synced", False)),
            "torn_reads": runner.torn_reads,
            "median_ch0_rtt_ms": snap.median_ch0_rtt_ms,
            "babble_err_start": bab_errs[0] if bab_errs else 0.0,
            "babble_err_end": bab_errs[-1] if bab_errs else 0.0,
            "entity_enrolled": eid,
            "first_word_verified": (tag_w == SourceTag.VERIFIED and ref_w == "apple"),
            "world_echo_verified": echo_ok,
            "sleep_committed": sleep_rep.committed,
            "subsystems_live": snap.subsystems_live,
            "areas_observed": len(snap.areas),
            "awake_nvme_writes": snap.awake_nvme_writes,
        }
    finally:
        runner.close()
        companion.stop()
        tori.close()
