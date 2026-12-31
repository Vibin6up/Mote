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
import struct
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch import Tensor

from mote.holon_store import EntityFile, _write_all_fsync_0600, merkle_radix_root
from mote.tori import RRNSAutobiographicalClock, ToriMind, WordHypothesis


_STREAM_MAGIC = b"MTCK0800"
_STREAM_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB hard chunk cap (< 128 MiB peak extra RAM!)
_HDR_LEN_STRUCT = struct.Struct("<8sI")


def _write_all_fd(fd: int, data: bytes | memoryview) -> None:
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        n = os.write(fd, view[written:])
        if n <= 0:
            raise OSError("Short write returned 0 bytes.")
        written += n


def _write_streaming_tensor_shard(
    path: Path,
    tensors: Dict[str, Tensor],
    *,
    chunk_bytes: int = _STREAM_CHUNK_BYTES,
) -> Tuple[str, int]:
    """Stream arbitrary-size tensors directly to a 0600 binary shard (<= 64 MiB chunks, incremental SHA-256)."""
    specs: Dict[str, Dict[str, Any]] = {}
    offset = 0
    for name, t in tensors.items():
        if not t.is_contiguous():
            raise ValueError(f"Streaming tensor {name!r} must be contiguous.")
        nbytes = int(t.numel() * t.element_size())
        specs[name] = {
            "dtype": str(t.dtype).replace("torch.", ""),
            "shape": list(t.shape),
            "offset": offset,
            "nbytes": nbytes,
        }
        offset += nbytes

    manifest_bytes = json.dumps({"tensors": specs}, separators=(",", ":")).encode("utf-8")
    header = _HDR_LEN_STRUCT.pack(_STREAM_MAGIC, len(manifest_bytes)) + manifest_bytes

    tmp_path = path.parent / f".tmp_{os.getpid()}_{path.name}"
    h = hashlib.sha256()
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        _write_all_fd(fd, header)
        h.update(header)
        total_written = len(header)

        for _, t in tensors.items():
            nbytes = int(t.numel() * t.element_size())
            if nbytes == 0:
                continue
            elem_sz = int(t.element_size())
            flat = t.detach().reshape(-1)
            elems_per_chunk = max(1, int(chunk_bytes) // elem_sz)
            for start in range(0, int(flat.numel()), elems_per_chunk):
                end = min(int(flat.numel()), start + elems_per_chunk)
                # Only materialize a single <= 64 MiB slice on CPU (never clones full 44 GiB slab!)
                sl = flat[start:end].cpu().contiguous()
                raw_mv = memoryview(sl.view(torch.uint8).numpy())
                _write_all_fd(fd, raw_mv)
                h.update(raw_mv)
                total_written += len(raw_mv)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp_path, path)
    dir_fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return h.hexdigest(), total_written


def _verify_file_sha256_streaming(path: Path, expected_sha256: str, *, chunk_bytes: int = _STREAM_CHUNK_BYTES) -> None:
    """Pre-verify a shard's SHA-256 in <= chunk_bytes RAM before mutating any live state."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            buf = fh.read(int(chunk_bytes))
            if not buf:
                break
            h.update(buf)
    if h.hexdigest() != expected_sha256:
        raise ValueError(f"Shard {path.name} SHA-256 integrity mismatch.")


_MAX_MANIFEST_BYTES: int = 16 * 1024 * 1024


def _read_streaming_tensor_shard(
    path: Path,
    expected_sha256: str,
    destinations: Dict[str, Tensor],
    *,
    chunk_bytes: int = _STREAM_CHUNK_BYTES,
    required_keys: Optional[set[str]] = None,
) -> Dict[str, Tensor]:
    """Verify SHA-256 & stream shard bytes directly into destination tensors (<= 64 MiB RAM)."""
    h = hashlib.sha256()
    loaded: Dict[str, Tensor] = {}
    with path.open("rb") as fh:
        prefix = fh.read(_HDR_LEN_STRUCT.size)
        if len(prefix) != _HDR_LEN_STRUCT.size:
            raise ValueError(f"Truncated streaming shard header: {path.name}")
        magic, mlen = _HDR_LEN_STRUCT.unpack(prefix)
        if magic != _STREAM_MAGIC:
            raise ValueError(f"Bad streaming shard magic in {path.name}")
        if mlen > _MAX_MANIFEST_BYTES:
            raise ValueError(f"Manifest length {mlen} exceeds safety cap {_MAX_MANIFEST_BYTES} in {path.name}")
        h.update(prefix)
        manifest_raw = fh.read(mlen)
        if len(manifest_raw) != mlen:
            raise ValueError(f"Truncated streaming shard manifest: {path.name}")
        h.update(manifest_raw)
        manifest = json.loads(manifest_raw.decode("utf-8"))
        specs: Dict[str, Dict[str, Any]] = manifest["tensors"]
        if required_keys:
            missing = sorted(set(required_keys) - set(specs.keys()))
            if missing:
                raise ValueError(f"Streaming shard {path.name} missing required tensors: {missing}")

        for name, spec in specs.items():
            nbytes = int(spec["nbytes"])
            dtype = getattr(torch, str(spec["dtype"]))
            shape = tuple(int(d) for d in spec["shape"])
            dst = destinations.get(name)
            if dst is not None:
                if tuple(dst.shape) != shape or dst.dtype != dtype:
                    raise ValueError(f"Shape/dtype mismatch restoring {name!r}: expected {shape}/{dtype}, got {tuple(dst.shape)}/{dst.dtype}.")
                flat_dst = dst.reshape(-1)
                elem_sz = int(dst.element_size())
                bytes_left = nbytes
                pos_elem = 0
                buf_ba = bytearray(min(nbytes, max(elem_sz, (int(chunk_bytes) // elem_sz) * elem_sz))) if nbytes > 0 else bytearray()
                mv_all = memoryview(buf_ba)
                while bytes_left > 0:
                    take = min(bytes_left, len(buf_ba))
                    mv = mv_all[:take]
                    got = 0
                    while got < take:
                        nr = fh.readinto(mv[got:])
                        if not nr:
                            raise ValueError(f"Truncated tensor payload for {name!r} in {path.name}")
                        got += nr
                    h.update(mv)
                    n_el = take // elem_sz
                    sl_t = torch.frombuffer(mv, dtype=torch.uint8).view(dtype)
                    flat_dst[pos_elem : pos_elem + n_el].copy_(sl_t.to(dst.device))
                    pos_elem += n_el
                    bytes_left -= take
                loaded[name] = dst
            else:
                chunks: List[bytes] = []
                bytes_left = nbytes
                while bytes_left > 0:
                    take = min(bytes_left, int(chunk_bytes))
                    buf = fh.read(take)
                    if len(buf) != take:
                        raise ValueError(f"Truncated tensor payload for {name!r} in {path.name}")
                    h.update(buf)
                    chunks.append(buf)
                    bytes_left -= take
                joined = b"".join(chunks)
                loaded[name] = torch.frombuffer(bytearray(joined), dtype=torch.uint8).view(dtype).reshape(shape).clone()

        # Hash any trailing bytes to catch appended tampering
        while True:
            extra = fh.read(int(chunk_bytes))
            if not extra:
                break
            h.update(extra)

    if h.hexdigest() != expected_sha256:
        raise ValueError(f"Shard {path.name} SHA-256 integrity mismatch.")
    return loaded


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

    def _prune_superseded_shards(self) -> int:
        """Delete shard files no longer referenced by either valid double-buffered superblock slot."""
        keep: set[str] = set()
        for slot in (0, 1):
            p = self._sb_path(slot)
            if not p.is_file():
                continue
            try:
                sb = json.loads(p.read_text(encoding="utf-8"))
                keep.update(str(v) for v in sb.get("shard_files", {}).values())
            except (OSError, ValueError, KeyError):
                continue
        removed = 0
        for fpath in self.shards_dir.iterdir():
            if fpath.is_file() and fpath.name not in keep:
                try:
                    fpath.unlink()
                    removed += 1
                except OSError:
                    pass
        return removed

    def save_checkpoint(
        self,
        tori: ToriMind,
        *,
        pager: Optional[Any] = None,
        wall_unix_s: Optional[float] = None,
        allow_sleep_transition: bool = True,
        chunk_bytes: int = _STREAM_CHUNK_BYTES,
    ) -> Dict[str, Any]:
        """Stream full brain state in <= 64 MiB chunks with 0600 perms, SHA-256 Merkle & pruning."""
        if not allow_sleep_transition:
            raise RuntimeError("Awake checkpoint write blocked (allow_sleep_transition=False).")

        new_epoch = self.epoch + 1
        saved_wall_s = float(time.time() if wall_unix_s is None else wall_unix_s)
        shard_files: Dict[str, str] = {}
        shard_hashes: Dict[int, str] = {}
        shard_formats: Dict[str, str] = {}

        # Shard 0: Stream Tier-0 control plane + VRAM column pool + BF16 overlay directly (zero full clone!)
        if bool(getattr(tori.pool, "is_v2", False)):
            s0_tensors = {
                "control_plane_buffer": tori.control_plane.buffer,
                "psi_pool_bf16": tori.pool.psi_pool_bf16,
                "nf4_domega_u32": tori.pool.nf4_domega_u32,
                "scales_meta_fp16": tori.pool.scales_meta_fp16,
                "col_area_ids": tori.pool.col_area_ids,
                "col_archetypes": tori.pool.col_archetypes,
                "col_awake_slots": tori.pool.col_awake_slots,
                "col_ahp_mask": tori.pool.col_ahp_mask,
                "bf16_overlay": tori.overlay.delta_w_bf16,
                "bf16_elig": tori.overlay.elig_bf16,
            }
        else:
            s0_tensors = {
                "control_plane_buffer": tori.control_plane.buffer,
                "psi_pool": tori.pool.psi_pool,
                "nf4_taps_u32": tori.pool.nf4_taps_u32,
                "scales_fp16": tori.pool.scales_fp16,
                "w_out_scale_fp16": tori.pool.w_out_scale_fp16,
                "omega_pool": tori.pool.omega_pool,
                "col_area_ids": tori.pool.col_area_ids,
                "col_archetypes": tori.pool.col_archetypes,
                "col_awake_slots": tori.pool.col_awake_slots,
                "col_ahp_mask": tori.pool.col_ahp_mask,
                "bf16_overlay": tori.overlay.delta_w_bf16,
                "bf16_elig": tori.overlay.elig_bf16,
            }
        s0_tmp = self.shards_dir / f".stage_s0_e{new_epoch:06d}.mtck"
        s0_dig, _ = _write_streaming_tensor_shard(s0_tmp, s0_tensors, chunk_bytes=chunk_bytes)
        s0_name = f"s0_e{new_epoch:06d}_{s0_dig[:12]}.mtck"
        os.replace(s0_tmp, self.shards_dir / s0_name)
        shard_files["0"] = s0_name
        shard_hashes[0] = s0_dig
        shard_formats["0"] = "mtck_stream_v1"

        # Shard 1: Compact metadata (Router, Growth, Holon, Entities, Lexicon, Clock, Homeostat, DIVA, Crus, Dicts)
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
        extra_plastic: Dict[str, Any] = {
            "diva_w_fwd": tori.diva.w_fwd.detach().cpu(),
            "diva_b_fwd": tori.diva.b_fwd.detach().cpu(),
            "diva_w_inv": tori.diva.w_inv.detach().cpu(),
            "diva_b_inv": tori.diva.b_inv.detach().cpu(),
            "crus_tap_weights": tori.ears.crus_filter.tap_weights.detach().cpu(),
            "overlay_sr_step": int(getattr(tori.overlay, "_sr_step", 0)),
            "opal_d1_go": tori.bilateral.opal.d1_go.detach().cpu(),
            "opal_d2_nogo": tori.bilateral.opal.d2_nogo.detach().cpu(),
            "opal_stn_brake": tori.bilateral.opal.stn_brake.detach().cpu(),
            "witness_next_log_prior": tori.witness_ledger._next_log_prior.detach().cpu(),
            "witness_last_recorded_tick": int(tori.witness_ledger._last_recorded_tick),
            "comoving_now_state": tori.comoving_now.state.detach().cpu(),
            "chartres_node": int(tori._chartres_node),
            "qutrit_diag": tori.qutrit_deliberator.diag.detach().cpu(),
            "qutrit_x12": tori.qutrit_deliberator.x12.detach().cpu(),
            "qutrit_x23": tori.qutrit_deliberator.x23.detach().cpu(),
            "qutrit_x13": tori.qutrit_deliberator.x13.detach().cpu(),
        }
        cb_obj = getattr(tori, "cerebellum", None)
        if cb_obj is not None:
            extra_plastic["cerebellum"] = {
                "cerebellum_mode": str(cb_obj.cerebellum_mode),
                "n_cells": int(cb_obj.n_cells),
                "sr_step": int(getattr(cb_obj, "_sr_step", 0)),
                "zone_scales_fp16": cb_obj.zone_scales_fp16.detach().cpu(),
                "cell_6bit_packed_u8": cb_obj.cell_6bit_packed_u8.detach().cpu(),
                "cell_nf4_u8": cb_obj.cell_nf4_u8.detach().cpu(),
            }
        if hasattr(tori, "dictionaries") and tori.dictionaries is not None:
            extra_plastic["dict_v1"] = tori.dictionaries.v1_contour_dict.atoms.detach().cpu()
            extra_plastic["dict_te"] = tori.dictionaries.te_object_dict.atoms.detach().cpu()
            extra_plastic["dict_a1"] = tori.dictionaries.a1_cochlear_dict.atoms.detach().cpu()
            extra_plastic["dict_diva"] = tori.dictionaries.diva_sidetone_dict.atoms.detach().cpu()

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
                "growth_next_col_id": int(tori.growth._next_col_id),
                "growth_tick": int(tori.growth.tick),
                "pkm_keys_126": {int(k): v.detach().cpu() for k, v in tori.pkm_specializer.keys_126.items()},
                "pkm_sister_pairs": [list(p) for p in getattr(tori.pkm_specializer, "sister_pairs", [])],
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
                "extra_plastic": extra_plastic,
            }
        )
        s1_dig = _sha256_bytes(s1_bytes)
        s1_name = f"s1_e{new_epoch:06d}_{s1_dig[:12]}.pt"
        _write_all_fsync_0600(self.shards_dir / s1_name, s1_bytes)
        shard_files["1"] = s1_name
        shard_hashes[1] = s1_dig
        shard_formats["1"] = "torch_meta"

        # Optional Shard 2: Stream MultiTierSlabPager flat tables + 44 GiB warm RAM slab directly (<= 64 MiB!)
        pager_meta: Optional[Dict[str, int]] = None
        if pager is not None:
            s2_tensors = {
                "page_table_vram": pager.page_table_vram,
                "page_table_warm": pager.page_table_warm,
                "page_table_cold": pager.page_table_cold,
                "vram_owner": pager.vram_owner,
                "vram_loaded_tick": pager.vram_loaded_tick,
                "warm_owner": pager.warm_owner,
                "mote_generation": pager.mote_generation,
                "last_touch_tick": pager.last_touch_tick,
                "warm_slab_u8": pager.warm_slab_u8,
            }
            if hasattr(pager, "_warm_row_width_u8"):
                s2_tensors["warm_row_width_u8"] = pager._warm_row_width_u8
            if hasattr(pager, "page_table_warm_width_u8"):
                s2_tensors["page_table_warm_width_u8"] = pager.page_table_warm_width_u8
            s2_tmp = self.shards_dir / f".stage_s2_e{new_epoch:06d}.mtck"
            s2_dig, _ = _write_streaming_tensor_shard(s2_tmp, s2_tensors, chunk_bytes=chunk_bytes)
            s2_name = f"s2_e{new_epoch:06d}_{s2_dig[:12]}.mtck"
            os.replace(s2_tmp, self.shards_dir / s2_name)
            shard_files["2"] = s2_name
            shard_hashes[2] = s2_dig
            shard_formats["2"] = "mtck_stream_v1"
            pager_meta = {
                "tile_format": str(getattr(pager, "tile_format", "")),
                "allocated_virtual_motes": int(pager.allocated_virtual_motes),
                "next_cold_page_id": int(pager.next_cold_page_id),
                "cold_bytes_written": int(pager.cold_bytes_written),
            }

        root = merkle_radix_root(shard_hashes)
        sb = {
            "epoch": new_epoch,
            "wall_unix_s": saved_wall_s,
            "tile_format": str(getattr(tori.pool, "tile_format", "v1")),
            "merkle_root": root,
            "shard_files": shard_files,
            "shard_formats": shard_formats,
            "shard_hashes": {str(k): v for k, v in shard_hashes.items()},
            "pager_meta": pager_meta,
        }
        sb_slot = new_epoch & 1
        _write_all_fsync_0600(self._sb_path(sb_slot), json.dumps(sb, indent=2).encode("utf-8"))
        self._prune_superseded_shards()
        self.epoch = new_epoch
        return sb

    def load_latest_checkpoint(
        self,
        tori: ToriMind,
        *,
        pager: Optional[Any] = None,
        resume_wall_unix_s: Optional[float] = None,
        chunk_bytes: int = _STREAM_CHUNK_BYTES,
    ) -> Dict[str, Any]:
        """Verify SHA-256 Merkle root, stream tensors back & fall back to alternate slot on tamper."""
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
                formats = sb.get("shard_formats", {})
                if merkle_radix_root(hashes) != sb["merkle_root"]:
                    raise ValueError(f"Superblock slot {slot} Merkle root mismatch.")

                # Pre-verify ALL shard SHA-256 digests in streaming <= 64 MiB reads BEFORE mutating live state!
                s0_fname = sb["shard_files"]["0"]
                s0_path = self.shards_dir / s0_fname
                s1_fname = sb["shard_files"]["1"]
                s1_path = self.shards_dir / s1_fname
                _verify_file_sha256_streaming(s0_path, hashes[0], chunk_bytes=chunk_bytes)
                s1_raw = s1_path.read_bytes()
                if _sha256_bytes(s1_raw) != hashes[1]:
                    raise ValueError(f"Shard 1 ({s1_fname}) SHA-256 integrity mismatch.")
                if pager is not None and "2" in sb["shard_files"]:
                    _verify_file_sha256_streaming(self.shards_dir / sb["shard_files"]["2"], hashes[2], chunk_bytes=chunk_bytes)
                s1 = _deserialize_torch_payload(s1_raw)

                # Restore Shard 0 (streaming MTCK0800 or legacy torch_meta)
                if bool(getattr(tori.pool, "is_v2", False)):
                    s0_dsts = {
                        "control_plane_buffer": tori.control_plane.buffer,
                        "psi_pool_bf16": tori.pool.psi_pool_bf16,
                        "nf4_domega_u32": tori.pool.nf4_domega_u32,
                        "scales_meta_fp16": tori.pool.scales_meta_fp16,
                        "col_area_ids": tori.pool.col_area_ids,
                        "col_archetypes": tori.pool.col_archetypes,
                        "col_awake_slots": tori.pool.col_awake_slots,
                        "col_ahp_mask": tori.pool.col_ahp_mask,
                        "bf16_overlay": tori.overlay.delta_w_bf16,
                        "bf16_elig": tori.overlay.elig_bf16,
                    }
                else:
                    s0_dsts = {
                        "control_plane_buffer": tori.control_plane.buffer,
                        "psi_pool": tori.pool.psi_pool,
                        "nf4_taps_u32": tori.pool.nf4_taps_u32,
                        "scales_fp16": tori.pool.scales_fp16,
                        "w_out_scale_fp16": tori.pool.w_out_scale_fp16,
                        "omega_pool": tori.pool.omega_pool,
                        "col_area_ids": tori.pool.col_area_ids,
                        "col_archetypes": tori.pool.col_archetypes,
                        "col_awake_slots": tori.pool.col_awake_slots,
                        "col_ahp_mask": tori.pool.col_ahp_mask,
                        "bf16_overlay": tori.overlay.delta_w_bf16,
                        "bf16_elig": tori.overlay.elig_bf16,
                    }
                saved_fmt = sb.get("tile_format")
                live_fmt = str(getattr(tori.pool, "tile_format", "v1"))
                if saved_fmt is not None and str(saved_fmt) != live_fmt:
                    saved_v2 = str(saved_fmt) != "v1"
                    live_v2 = bool(getattr(tori.pool, "is_v2", False))
                    if saved_v2 != live_v2:
                        raise ValueError(
                            f"Checkpoint tile_format mismatch: saved={saved_fmt!r}, live={live_fmt!r}."
                        )

                if formats.get("0") == "mtck_stream_v1" or s0_fname.endswith(".mtck"):
                    _read_streaming_tensor_shard(
                        s0_path,
                        hashes[0],
                        s0_dsts,
                        chunk_bytes=chunk_bytes,
                        required_keys=set(s0_dsts.keys()),
                    )
                else:
                    s0_raw = s0_path.read_bytes()
                    if _sha256_bytes(s0_raw) != hashes[0]:
                        raise ValueError(f"Shard 0 ({s0_fname}) SHA-256 integrity mismatch.")
                    s0 = _deserialize_torch_payload(s0_raw)
                    for k, dst in s0_dsts.items():
                        dst.copy_(s0[k].to(tori.device))
                if hasattr(tori.pool, "rebuild_awake_slot_table"):
                    tori.pool.rebuild_awake_slot_table()

                # Restore Shard 1: Router, Growth, Holon, Entities, Lexicon, Clock, Homeostat, DIVA, Crus, Dicts
                tori.tick = int(s1["tick"])
                tori.router._postings = {int(k): list(v) for k, v in s1["router_postings"].items()}
                tori.router._col_bucket = {int(k): int(v) for k, v in s1["router_col_bucket"].items()}
                tori.router._col_subsystem = dict(s1["router_col_subsystem"])
                tori.router._vram_resident = set(int(x) for x in s1["router_vram_resident"])
                tori.router._sub_resident = {name: set() for name, _ in tori.router.quotas}
                for cid in tori.router._vram_resident:
                    sub = tori.router._col_subsystem.get(cid, "open_association_dmn")
                    tori.router._sub_resident.setdefault(sub, set()).add(cid)
                if hasattr(tori.router, "rebuild_resident_lists"):
                    tori.router.rebuild_resident_lists()

                from mote.growth import MoteLifecycleRecord

                tori.growth.records = {int(k): MoteLifecycleRecord(**v) for k, v in s1["growth_records"].items()}
                tori.growth.quiescent_blobs = {int(k): bytes(v) for k, v in s1["growth_quiescent_blobs"].items()}
                tori.growth.exc_gain = float(s1["growth_exc_gain"])
                tori.growth.splits_total = int(s1["growth_splits_total"])
                tori.growth._next_col_id = int(
                    s1.get("growth_next_col_id", max(tori.growth.records.keys(), default=-1) + 1)
                )
                tori.growth.tick = int(
                    s1.get(
                        "growth_tick",
                        max((r.last_routed_tick for r in tori.growth.records.values()), default=0),
                    )
                )
                if "pkm_keys_126" in s1:
                    tori.pkm_specializer.keys_126 = {
                        int(k): v.detach().cpu().clone() for k, v in s1["pkm_keys_126"].items()
                    }
                if "pkm_sister_pairs" in s1 and hasattr(tori.pkm_specializer, "sister_pairs"):
                    tori.pkm_specializer.sister_pairs = [(int(p[0]), int(p[1])) for p in s1["pkm_sister_pairs"]]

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

                ep_pl = s1.get("extra_plastic")
                if isinstance(ep_pl, dict):
                    if "diva_w_fwd" in ep_pl:
                        tori.diva.w_fwd.copy_(ep_pl["diva_w_fwd"])
                        tori.diva.b_fwd.copy_(ep_pl["diva_b_fwd"])
                        tori.diva.w_inv.copy_(ep_pl["diva_w_inv"])
                        tori.diva.b_inv.copy_(ep_pl["diva_b_inv"])
                    if "crus_tap_weights" in ep_pl:
                        tori.ears.crus_filter.tap_weights.copy_(ep_pl["crus_tap_weights"])
                    if "overlay_sr_step" in ep_pl and hasattr(tori.overlay, "_sr_step"):
                        tori.overlay._sr_step = int(ep_pl["overlay_sr_step"])
                    if "opal_d1_go" in ep_pl:
                        tori.bilateral.opal.d1_go.copy_(ep_pl["opal_d1_go"].to(tori.bilateral.opal.device))
                        tori.bilateral.opal.d2_nogo.copy_(ep_pl["opal_d2_nogo"].to(tori.bilateral.opal.device))
                        tori.bilateral.opal.stn_brake.copy_(ep_pl["opal_stn_brake"].to(tori.bilateral.opal.device))
                    if "witness_next_log_prior" in ep_pl:
                        tori.witness_ledger._next_log_prior = ep_pl["witness_next_log_prior"].clone()
                        tori.witness_ledger._last_recorded_tick = int(ep_pl.get("witness_last_recorded_tick", -1))
                        tori.witness_ledger._pending_tick = None
                        tori.witness_ledger._pending_log_prior = None
                    if "comoving_now_state" in ep_pl:
                        tori.comoving_now.state.copy_(ep_pl["comoving_now_state"].to(tori.comoving_now.state.device))
                    if "chartres_node" in ep_pl:
                        tori._chartres_node = int(ep_pl["chartres_node"])
                    if "qutrit_diag" in ep_pl:
                        tori.qutrit_deliberator.diag.copy_(ep_pl["qutrit_diag"].to(tori.qutrit_deliberator.diag.device))
                        tori.qutrit_deliberator.x12.copy_(ep_pl["qutrit_x12"].to(tori.qutrit_deliberator.x12.device))
                        tori.qutrit_deliberator.x23.copy_(ep_pl["qutrit_x23"].to(tori.qutrit_deliberator.x23.device))
                        tori.qutrit_deliberator.x13.copy_(ep_pl["qutrit_x13"].to(tori.qutrit_deliberator.x13.device))
                    cb_pl = ep_pl.get("cerebellum")
                    cb_obj = getattr(tori, "cerebellum", None)
                    if isinstance(cb_pl, dict) and cb_obj is not None:
                        if str(cb_pl.get("cerebellum_mode")) != str(cb_obj.cerebellum_mode) or int(cb_pl.get("n_cells", -1)) != int(cb_obj.n_cells):
                            raise ValueError("Checkpoint cerebellum mode/size mismatch.")
                        cb_obj._sr_step = int(cb_pl.get("sr_step", 0))
                        cb_obj.zone_scales_fp16.copy_(cb_pl["zone_scales_fp16"].to(cb_obj.device))
                        if cb_pl["cell_6bit_packed_u8"].shape == cb_obj.cell_6bit_packed_u8.shape:
                            cb_obj.cell_6bit_packed_u8.copy_(cb_pl["cell_6bit_packed_u8"].to(cb_obj.device))
                        if cb_pl["cell_nf4_u8"].shape == cb_obj.cell_nf4_u8.shape:
                            cb_obj.cell_nf4_u8.copy_(cb_pl["cell_nf4_u8"].to(cb_obj.device))
                    if hasattr(tori, "dictionaries") and tori.dictionaries is not None:
                        if "dict_v1" in ep_pl:
                            tori.dictionaries.v1_contour_dict.atoms.copy_(ep_pl["dict_v1"])
                            tori.dictionaries.v1_contour_dict._cached_lipschitz = None
                        if "dict_te" in ep_pl:
                            tori.dictionaries.te_object_dict.atoms.copy_(ep_pl["dict_te"])
                            tori.dictionaries.te_object_dict._cached_lipschitz = None
                        if "dict_a1" in ep_pl:
                            tori.dictionaries.a1_cochlear_dict.atoms.copy_(ep_pl["dict_a1"])
                            tori.dictionaries.a1_cochlear_dict._cached_lipschitz = None
                        if "dict_diva" in ep_pl:
                            tori.dictionaries.diva_sidetone_dict.atoms.copy_(ep_pl["dict_diva"])
                            tori.dictionaries.diva_sidetone_dict._cached_lipschitz = None

                if pager is not None and "2" in sb["shard_files"]:
                    s2_fname = sb["shard_files"]["2"]
                    s2_path = self.shards_dir / s2_fname
                    s2_dsts = {
                        "page_table_vram": pager.page_table_vram,
                        "page_table_warm": pager.page_table_warm,
                        "page_table_cold": pager.page_table_cold,
                        "vram_owner": pager.vram_owner,
                        "vram_loaded_tick": pager.vram_loaded_tick,
                        "warm_owner": pager.warm_owner,
                        "mote_generation": pager.mote_generation,
                        "last_touch_tick": pager.last_touch_tick,
                        "warm_slab_u8": pager.warm_slab_u8,
                    }
                    if hasattr(pager, "_warm_row_width_u8"):
                        s2_dsts["warm_row_width_u8"] = pager._warm_row_width_u8
                    if hasattr(pager, "page_table_warm_width_u8"):
                        s2_dsts["page_table_warm_width_u8"] = pager.page_table_warm_width_u8
                    if formats.get("2") == "mtck_stream_v1" or s2_fname.endswith(".mtck"):
                        pm = sb.get("pager_meta") or {}
                        saved_pfmt = pm.get("tile_format")
                        live_pfmt = str(getattr(pager, "tile_format", ""))
                        if saved_pfmt and live_pfmt and str(saved_pfmt) != live_pfmt:
                            raise ValueError(
                                f"Checkpoint pager tile_format mismatch: saved={saved_pfmt!r}, live={live_pfmt!r}."
                            )
                        _read_streaming_tensor_shard(s2_path, hashes[2], s2_dsts, chunk_bytes=chunk_bytes)
                        pager.allocated_virtual_motes = int(pm.get("allocated_virtual_motes", 0))
                        pager.next_cold_page_id = int(pm.get("next_cold_page_id", 0))
                        pager.cold_bytes_written = int(pm.get("cold_bytes_written", 0))
                    else:
                        s2_raw = s2_path.read_bytes()
                        if _sha256_bytes(s2_raw) != hashes[2]:
                            raise ValueError(f"Shard 2 ({s2_fname}) SHA-256 integrity mismatch.")
                        s2 = _deserialize_torch_payload(s2_raw)
                        for k, dst in s2_dsts.items():
                            dst.copy_(s2[k])
                        pager.allocated_virtual_motes = int(s2["allocated_virtual_motes"])
                        pager.next_cold_page_id = int(s2["next_cold_page_id"])
                        pager.cold_bytes_written = int(s2["cold_bytes_written"])
                    # Rebuild O(1) free stacks cleanly after load
                    pager._free_vram_stack = (pager.vram_owner == -1).nonzero(as_tuple=False).reshape(-1).flip(0).tolist()
                    pager._free_warm_stack = (pager.warm_owner == -1).nonzero(as_tuple=False).reshape(-1).flip(0).tolist()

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
