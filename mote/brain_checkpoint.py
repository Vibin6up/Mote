# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Atomic double-buffered 0600 Merkle brain checkpoint save/resume (Sprint B2 / Gate B-02).

Saves and restores the complete live ToriMind state (Tier-0 818 KiB control plane,
VRAM column pool + BF16 overlay, optional MultiTierSlabPager tables/warm slab,
PKM router postings, growth records, ObliqueNullspaceHolon, EntityHolonRegistry,
OmegaLexicalGrounder, RRNSAutobiographicalClock & homeostat state) with SHA-256
Merkle verification, tamper fallback to the alternate superblock slot, and
wall-clock reboot-gap continuity.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mote.holon_store import EntityFile, _write_all_fsync_0600, merkle_radix_root
from mote.tori import RRNSAutobiographicalClock, ToriMind, WordHypothesis


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _serialize_torch_payload(payload: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    torch.save(payload, buf)
    return buf.getvalue()


def _deserialize_torch_payload(data: bytes) -> Dict[str, Any]:
    buf = io.BytesIO(data)
    return torch.load(buf, map_location="cpu", weights_only=False)


class BrainCheckpointManager:
    """Double-buffered 0600 atomic Merkle brain save/resume manager."""

    def __init__(self, ckpt_dir: str | Path) -> None:
        self.ckpt_dir = Path(ckpt_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.ckpt_dir, 0o700)
        self.shards_dir = self.ckpt_dir / "shards"
        self.shards_dir.mkdir(exist_ok=True)
        os.chmod(self.shards_dir, 0o700)
        self.epoch: int = self._detect_latest_epoch()

    def _sb_path(self, slot: int) -> Path:
        return self.ckpt_dir / f"brain_ckpt_{slot}.json"

    def _detect_latest_epoch(self) -> int:
        best = 0
        for slot in (0, 1):
            p = self._sb_path(slot)
            if p.is_file():
                try:
                    sb = json.loads(p.read_text(encoding="utf-8"))
                    best = max(best, int(sb.get("epoch", 0)))
                except (OSError, ValueError, KeyError):
                    continue
        return best

    def save_checkpoint(
        self,
        tori: ToriMind,
        *,
        pager: Optional[Any] = None,
        wall_unix_s: Optional[float] = None,
        allow_sleep_transition: bool = True,
    ) -> Dict[str, Any]:
        """Atomically persist full brain state with 0600 perms and SHA-256 Merkle verification."""
        if not allow_sleep_transition:
            raise RuntimeError("Awake checkpoint write blocked (allow_sleep_transition=False).")

        new_epoch = self.epoch + 1
        saved_wall_s = float(time.time() if wall_unix_s is None else wall_unix_s)

        # Shard 0: Tier-0 pinned L2 control plane (exact 837,632 B) + column pool + BF16 overlay
        s0_bytes = _serialize_torch_payload(
            {
                "control_plane_buffer": tori.control_plane.buffer.detach().cpu().clone(),
                "psi_pool": tori.pool.psi_pool.detach().cpu().clone(),
                "nf4_taps_u32": tori.pool.nf4_taps_u32.detach().cpu().clone(),
                "scales_fp16": tori.pool.scales_fp16.detach().cpu().clone(),
                "w_out_scale_fp16": tori.pool.w_out_scale_fp16.detach().cpu().clone(),
                "omega_pool": tori.pool.omega_pool.detach().cpu().clone(),
                "col_area_ids": tori.pool.col_area_ids.detach().cpu().clone(),
                "col_archetypes": tori.pool.col_archetypes.detach().cpu().clone(),
                "col_awake_slots": tori.pool.col_awake_slots.detach().cpu().clone(),
                "col_ahp_mask": tori.pool.col_ahp_mask.detach().cpu().clone(),
                "bf16_overlay": tori.overlay.delta_w_bf16.detach().cpu().clone(),
                "bf16_elig": tori.overlay.elig_bf16.detach().cpu().clone(),
            }
        )

        # Shard 1: Router, growth, Holon, Entities, Lexicon, Clock & Homeostat metadata
        entities_ser = {
            eid: {
                "entity_id": ef.entity_id,
                "id_vec": ef.id_vec.detach().cpu(),
                "voice_vec": ef.voice_vec.detach().cpu(),
                "face_vec": ef.face_vec.detach().cpu(),
                "bond_score": float(ef.bond_score),
                "last_seen_day": float(ef.last_seen_day),
                "last_bond_consolidation_day": float(ef.last_bond_consolidation_day),
                "interaction_count": int(ef.interaction_count),
                "perspective_notes": list(ef.perspective_notes),
            }
            for eid, ef in tori.entities.entities.items()
        }
        lex_hyps_ser = {
            tok: {
                ref_id: {"ref_id": h.ref_id, "phi": float(h.phi), "proto_vec": h.proto_vec.detach().cpu()}
                for ref_id, h in refs.items()
            }
            for tok, refs in tori.lexicon.hypotheses.items()
        }
        s1_bytes = _serialize_torch_payload(
            {
                "tick": int(tori.tick),
                "router_postings": {int(k): list(v) for k, v in tori.router._postings.items()},
                "router_col_bucket": {int(k): int(v) for k, v in tori.router._col_bucket.items()},
                "router_col_subsystem": dict(tori.router._col_subsystem),
                "router_vram_resident": sorted(int(x) for x in tori.router._vram_resident),
                "growth_records": {int(k): asdict(v) for k, v in tori.growth.records.items()},
                "growth_quiescent_blobs": {int(k): bytes(v) for k, v in tori.growth.quiescent_blobs.items()},
                "growth_exc_gain": float(tori.growth.exc_gain),
                "growth_splits_total": int(tori.growth.splits_total),
                "holon_keys": {k: v.detach().cpu() for k, v in tori.holon._keys.items()},
                "holon_values": {k: v.detach().cpu() for k, v in tori.holon._values.items()},
                "holon_entities": dict(tori.holon._entities),
                "entities": entities_ser,
                "lexicon_hypotheses": lex_hyps_ser,
                "lexicon_verified": dict(tori.lexicon.verified_lexicon),
                "clock_residues": list(tori.clock.residues),
                "clock_tau_ext": float(tori.clock.tau_ext),
                "clock_tau_int": float(tori.clock.tau_int),
                "clock_current_day": float(tori.clock.current_day),
                "clock_tick_count": int(tori.clock.tick_count),
                "clock_nucleus_q": tori.clock.nucleus_q.detach().cpu(),
                "clock_conjugate_keys": [q.detach().cpu() for q in tori.clock.conjugate_keys],
                "homeostat_state": asdict(tori.bilateral.homeostat.state),
            }
        )

        shards: Dict[int, bytes] = {0: s0_bytes, 1: s1_bytes}

        # Optional Shard 2: MultiTierSlabPager flat tables + warm RAM slab
        if pager is not None:
            shards[2] = _serialize_torch_payload(
                {
                    "page_table_vram": pager.page_table_vram.detach().cpu().clone(),
                    "page_table_warm": pager.page_table_warm.detach().cpu().clone(),
                    "page_table_cold": pager.page_table_cold.detach().cpu().clone(),
                    "vram_owner": pager.vram_owner.detach().cpu().clone(),
                    "vram_loaded_tick": pager.vram_loaded_tick.detach().cpu().clone(),
                    "warm_owner": pager.warm_owner.detach().cpu().clone(),
                    "mote_generation": pager.mote_generation.detach().cpu().clone(),
                    "last_touch_tick": pager.last_touch_tick.detach().cpu().clone(),
                    "warm_slab_u8": pager.warm_slab_u8.detach().cpu().clone(),
                    "allocated_virtual_motes": int(pager.allocated_virtual_motes),
                    "next_cold_page_id": int(pager.next_cold_page_id),
                    "cold_bytes_written": int(pager.cold_bytes_written),
                }
            )

        shard_files: Dict[str, str] = {}
        shard_hashes: Dict[int, str] = {}
        for sid, raw in shards.items():
            dig = _sha256_bytes(raw)
            fname = f"s{sid}_e{new_epoch:06d}_{dig[:12]}.pt"
            _write_all_fsync_0600(self.shards_dir / fname, raw)
            shard_files[str(sid)] = fname
            shard_hashes[sid] = dig

        root = merkle_radix_root(shard_hashes)
        sb = {
            "epoch": new_epoch,
            "wall_unix_s": saved_wall_s,
            "merkle_root": root,
            "shard_files": shard_files,
            "shard_hashes": {str(k): v for k, v in shard_hashes.items()},
        }
        sb_slot = new_epoch & 1
        _write_all_fsync_0600(self._sb_path(sb_slot), json.dumps(sb, indent=2).encode("utf-8"))
        self.epoch = new_epoch
        return sb

    def load_latest_checkpoint(
        self,
        tori: ToriMind,
        *,
        pager: Optional[Any] = None,
        resume_wall_unix_s: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Verify SHA-256 Merkle root, fall back to alternate slot on tamper & restore full state."""
        candidates: List[Tuple[int, int, Dict[str, Any]]] = []
        for slot in (0, 1):
            p = self._sb_path(slot)
            if not p.is_file():
                continue
            try:
                sb = json.loads(p.read_text(encoding="utf-8"))
                candidates.append((int(sb["epoch"]), slot, sb))
            except (OSError, ValueError, KeyError):
                continue
        candidates.sort(key=lambda t: t[0], reverse=True)
        if not candidates:
            raise FileNotFoundError(f"No valid brain checkpoints found under {self.ckpt_dir}.")

        last_err: Optional[Exception] = None
        for ep, slot, sb in candidates:
            try:
                hashes = {int(k): str(v) for k, v in sb["shard_hashes"].items()}
                if merkle_radix_root(hashes) != sb["merkle_root"]:
                    raise ValueError(f"Superblock slot {slot} Merkle root mismatch.")
                loaded_shards: Dict[int, Dict[str, Any]] = {}
                for sid_str, fname in sb["shard_files"].items():
                    sid = int(sid_str)
                    raw = (self.shards_dir / fname).read_bytes()
                    if _sha256_bytes(raw) != hashes[sid]:
                        raise ValueError(f"Shard {sid} ({fname}) SHA-256 integrity mismatch.")
                    loaded_shards[sid] = _deserialize_torch_payload(raw)

                # Restore Shard 0: Tier-0 control plane + pool + BF16 overlay
                s0 = loaded_shards[0]
                dev = tori.device
                tori.control_plane.buffer.copy_(s0["control_plane_buffer"].to(dev))
                tori.pool.psi_pool.copy_(s0["psi_pool"].to(dev))
                tori.pool.nf4_taps_u32.copy_(s0["nf4_taps_u32"].to(dev))
                tori.pool.scales_fp16.copy_(s0["scales_fp16"].to(dev))
                tori.pool.w_out_scale_fp16.copy_(s0["w_out_scale_fp16"].to(dev))
                tori.pool.omega_pool.copy_(s0["omega_pool"].to(dev))
                tori.pool.col_area_ids.copy_(s0["col_area_ids"].to(dev))
                tori.pool.col_archetypes.copy_(s0["col_archetypes"].to(dev))
                tori.pool.col_awake_slots.copy_(s0["col_awake_slots"].to(dev))
                tori.pool.col_ahp_mask.copy_(s0["col_ahp_mask"].to(dev))
                tori.overlay.delta_w_bf16.copy_(s0["bf16_overlay"].to(dev))
                tori.overlay.elig_bf16.copy_(s0["bf16_elig"].to(dev))

                # Restore Shard 1: Router, Growth, Holon, Entities, Lexicon, Clock & Homeostat
                s1 = loaded_shards[1]
                tori.tick = int(s1["tick"])
                tori.router._postings = {int(k): list(v) for k, v in s1["router_postings"].items()}
                tori.router._col_bucket = {int(k): int(v) for k, v in s1["router_col_bucket"].items()}
                tori.router._col_subsystem = dict(s1["router_col_subsystem"])
                tori.router._vram_resident = set(int(x) for x in s1["router_vram_resident"])
                tori.router._sub_resident = {name: set() for name, _ in tori.router.quotas}
                for cid in tori.router._vram_resident:
                    sub = tori.router._col_subsystem.get(cid, "open_association_dmn")
                    tori.router._sub_resident.setdefault(sub, set()).add(cid)

                from mote.growth import MoteLifecycleRecord

                tori.growth.records = {int(k): MoteLifecycleRecord(**v) for k, v in s1["growth_records"].items()}
                tori.growth.quiescent_blobs = {int(k): bytes(v) for k, v in s1["growth_quiescent_blobs"].items()}
                tori.growth.exc_gain = float(s1["growth_exc_gain"])
                tori.growth.splits_total = int(s1["growth_splits_total"])

                tori.holon._keys = {k: v.clone() for k, v in s1["holon_keys"].items()}
                tori.holon._values = {k: v.clone() for k, v in s1["holon_values"].items()}
                tori.holon._entities = dict(s1["holon_entities"])
                tori.holon._rebuild_exact()

                tori.entities.entities = {
                    eid: EntityFile(
                        entity_id=d["entity_id"],
                        id_vec=d["id_vec"].clone(),
                        voice_vec=d["voice_vec"].clone(),
                        face_vec=d["face_vec"].clone(),
                        bond_score=float(d["bond_score"]),
                        last_seen_day=float(d["last_seen_day"]),
                        last_bond_consolidation_day=float(d["last_bond_consolidation_day"]),
                        interaction_count=int(d["interaction_count"]),
                        perspective_notes=list(d["perspective_notes"]),
                    )
                    for eid, d in s1["entities"].items()
                }
                tori.lexicon.hypotheses = {
                    tok: {
                        ref_id: WordHypothesis(ref_id=h["ref_id"], phi=float(h["phi"]), proto_vec=h["proto_vec"].clone())
                        for ref_id, h in refs.items()
                    }
                    for tok, refs in s1["lexicon_hypotheses"].items()
                }
                tori.lexicon.verified_lexicon = dict(s1["lexicon_verified"])

                tori.clock.residues = list(s1["clock_residues"])
                tori.clock.tau_ext = float(s1["clock_tau_ext"])
                tori.clock.tau_int = float(s1["clock_tau_int"])
                tori.clock.current_day = float(s1["clock_current_day"])
                tori.clock.tick_count = int(s1["clock_tick_count"])
                tori.clock.nucleus_q = s1["clock_nucleus_q"].clone()
                tori.clock.conjugate_keys = [q.clone() for q in s1["clock_conjugate_keys"]]

                hs = tori.bilateral.homeostat.state
                for k, v in s1["homeostat_state"].items():
                    if hasattr(hs, k):
                        setattr(hs, k, v)

                if pager is not None and 2 in loaded_shards:
                    s2 = loaded_shards[2]
                    pager.page_table_vram.copy_(s2["page_table_vram"])
                    pager.page_table_warm.copy_(s2["page_table_warm"])
                    pager.page_table_cold.copy_(s2["page_table_cold"])
                    pager.vram_owner.copy_(s2["vram_owner"])
                    pager.vram_loaded_tick.copy_(s2["vram_loaded_tick"])
                    pager.warm_owner.copy_(s2["warm_owner"])
                    pager.mote_generation.copy_(s2["mote_generation"])
                    pager.last_touch_tick.copy_(s2["last_touch_tick"])
                    pager.warm_slab_u8.copy_(s2["warm_slab_u8"])
                    pager.allocated_virtual_motes = int(s2["allocated_virtual_motes"])
                    pager.next_cold_page_id = int(s2["next_cold_page_id"])
                    pager.cold_bytes_written = int(s2["cold_bytes_written"])

                # Wall-clock reboot-gap continuity
                saved_wall_s = float(sb["wall_unix_s"])
                now_s = float(saved_wall_s if resume_wall_unix_s is None else resume_wall_unix_s)
                delta_s = max(0.0, now_s - saved_wall_s)
                gap_ticks, gap_decay = (0, 1.0)
                if delta_s > 0.0:
                    gap_ticks, gap_decay = tori.handle_wall_clock_reboot_gap(delta_s)

                self.epoch = ep
                return {
                    "epoch": ep,
                    "slot_used": slot,
                    "fell_back": slot != candidates[0][1],
                    "merkle_root": sb["merkle_root"],
                    "wall_gap_s": delta_s,
                    "gap_ticks_advanced": gap_ticks,
                    "gap_btsp_decay": gap_decay,
                }
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                last_err = exc
                continue

        raise RuntimeError(f"All brain checkpoint slots failed verification: {last_err}")
