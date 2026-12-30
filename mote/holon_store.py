# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""2 MiB atomic CoW Merkle cartridge store, ridge-guarded Holon & spaced multi-year EntityID bank."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import torch
from torch import Tensor

from mote.column_spec import EntityBondPersistenceSpec

EXTENT_ALIGN_BYTES = 2 * 1024 * 1024  # 2 MiB NAND erase-block aligned CoW extent


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def merkle_radix_root(page_hashes: Dict[int, str], fanout: int = 16) -> str:
    """Compute a deterministic 16-ary SHA-256 Merkle root over non-negative page IDs."""
    if fanout < 2:
        raise ValueError(f"Merkle fanout must be >= 2, got {fanout}.")
    if not page_hashes:
        return _sha256_hex(b"EMPTY_MOTE_MERKLE_ROOT")
    if any(int(k) < 0 for k in page_hashes.keys()):
        raise ValueError("Merkle page_id keys must be non-negative integers.")
    level: Dict[int, str] = {int(k): v for k, v in sorted(page_hashes.items())}
    while len(level) > 1 or (0 not in level):
        next_level: Dict[int, List[Tuple[int, str]]] = {}
        for idx, digest in sorted(level.items()):
            parent = idx // fanout
            next_level.setdefault(parent, []).append((idx, digest))
        level = {
            parent: _sha256_hex(
                "".join(f"{ci}:{cd};" for ci, cd in children).encode("ascii")
            )
            for parent, children in sorted(next_level.items())
        }
        if len(level) == 1 and next(iter(level.keys())) == 0:
            break
    return level[next(iter(level.keys()))]


def _write_all_fsync_0600(path: Path, data: bytes) -> None:
    """Loop os.write until all bytes flush, enforce 0600, fsync file & parent dir atomically."""
    tmp_path = path.parent / f".tmp_{os.getpid()}_{path.name}"
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError("Short write returned 0 bytes.")
            written += n
        os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp_path, path)
    dir_fd = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


class CoWMerkleCartridgeStore:
    """Zero-awake-write atomic 2 MiB Copy-on-Write Merkle cartridge store (0600 permissions)."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root_dir, 0o700)
        self.extents_dir = self.root_dir / "extents"
        self.extents_dir.mkdir(exist_ok=True)
        os.chmod(self.extents_dir, 0o700)

        self.epoch: int = 0
        self.live_page_files: Dict[int, str] = {}
        self.live_page_hashes: Dict[int, str] = {}
        self.live_root: str = merkle_radix_root({})

        self._shadow_epoch: Optional[int] = None
        self._shadow_page_files: Dict[int, str] = {}
        self._shadow_page_hashes: Dict[int, str] = {}
        self._shadow_created_files: Set[str] = set()
        self._shadow_root: Optional[str] = None

        self.awake_mode: bool = True
        self.awake_write_count: int = 0
        self.committed_epochs: int = 0
        self.rolled_back_epochs: int = 0

        self._reload_latest_valid_superblock()

    def _superblock_path(self, slot: int) -> Path:
        return self.root_dir / f"superblock_{slot}.json"

    def _reload_latest_valid_superblock(self) -> None:
        """Reload highest-epoch valid superblock whose Merkle root verifies on disk."""
        candidates = []
        for slot in (0, 1):
            p = self._superblock_path(slot)
            if not p.is_file():
                continue
            try:
                sb = json.loads(p.read_text(encoding="utf-8"))
                ep = int(sb["epoch"])
                pages = {int(k): str(v) for k, v in sb["pages"].items()}
                hashes = {int(k): str(v) for k, v in sb["hashes"].items()}
                if merkle_radix_root(hashes) == sb["merkle_root"]:
                    candidates.append((ep, sb["merkle_root"], pages, hashes))
            except (ValueError, KeyError, OSError):
                continue
        if candidates:
            candidates.sort(key=lambda t: t[0], reverse=True)
            ep, root, pages, hashes = candidates[0]
            self.epoch = ep
            self.live_root = root
            self.live_page_files = pages
            self.live_page_hashes = hashes

    def begin_shadow_epoch(self) -> int:
        if self.awake_mode:
            raise RuntimeError("Cannot open CoW write epoch while awake_mode=True (zero awake NVMe writes).")
        self._shadow_epoch = self.epoch + 1
        self._shadow_page_files = dict(self.live_page_files)
        self._shadow_page_hashes = dict(self.live_page_hashes)
        self._shadow_created_files.clear()
        self._shadow_root = None
        return self._shadow_epoch

    def stage_dirty_extent(self, page_id: int, raw_payload: bytes) -> str:
        if page_id < 0:
            raise ValueError(f"page_id must be >= 0, got {page_id}.")
        if self.awake_mode:
            self.awake_write_count += 1
            raise RuntimeError("Forbidden write during awake_mode=True.")
        if self._shadow_epoch is None:
            raise RuntimeError("No active shadow epoch; call begin_shadow_epoch() first.")

        pad_len = (-len(raw_payload)) % EXTENT_ALIGN_BYTES
        extent = raw_payload + (b"\x00" * pad_len) if len(raw_payload) > 0 else b"\x00" * EXTENT_ALIGN_BYTES
        digest = _sha256_hex(extent)
        fname = f"p{int(page_id):06d}_e{self._shadow_epoch:06d}_{digest[:12]}.bin"
        _write_all_fsync_0600(self.extents_dir / fname, extent)
        self._shadow_created_files.add(fname)
        self._shadow_page_files[int(page_id)] = fname
        self._shadow_page_hashes[int(page_id)] = digest
        self._shadow_root = merkle_radix_root(self._shadow_page_hashes)
        return digest

    def commit_shadow_epoch(self, *, external_gate_passed: bool) -> Tuple[bool, str, float]:
        t0 = time.perf_counter()
        if self._shadow_epoch is None:
            raise RuntimeError("No active shadow epoch.")
        live_files_set = set(self.live_page_files.values())
        if not external_gate_passed:
            for fname in list(self._shadow_created_files):
                if fname not in live_files_set:
                    fpath = self.extents_dir / fname
                    if fpath.is_file():
                        fpath.unlink()
            self._shadow_epoch = None
            self._shadow_page_files.clear()
            self._shadow_page_hashes.clear()
            self._shadow_created_files.clear()
            self._shadow_root = None
            self.rolled_back_epochs += 1
            return False, self.live_root, (time.perf_counter() - t0) * 1000.0

        new_epoch = self._shadow_epoch
        new_root = self._shadow_root or merkle_radix_root(self._shadow_page_hashes)
        sb_slot = new_epoch & 1
        sb_data = json.dumps(
            {
                "epoch": new_epoch,
                "merkle_root": new_root,
                "pages": {str(k): v for k, v in self._shadow_page_files.items()},
                "hashes": {str(k): v for k, v in self._shadow_page_hashes.items()},
            },
            indent=2,
        ).encode("utf-8")
        _write_all_fsync_0600(self._superblock_path(sb_slot), sb_data)

        # Clean up retired extent files no longer referenced by either superblock slot
        keep_files = set(self._shadow_page_files.values()) | live_files_set
        for slot in (0, 1):
            sp = self._superblock_path(slot)
            if slot == sb_slot or not sp.is_file():
                continue
            try:
                other_sb = json.loads(sp.read_text(encoding="utf-8"))
                keep_files.update(str(v) for v in other_sb.get("pages", {}).values())
            except (OSError, ValueError, KeyError):
                continue
        for fpath in self.extents_dir.iterdir():
            if fpath.is_file() and fpath.name not in keep_files:
                try:
                    fpath.unlink()
                except OSError:
                    pass

        self.epoch = new_epoch
        self.live_page_files = dict(self._shadow_page_files)
        self.live_page_hashes = dict(self._shadow_page_hashes)
        self.live_root = new_root
        self._shadow_epoch = None
        self._shadow_page_files.clear()
        self._shadow_page_hashes.clear()
        self._shadow_created_files.clear()
        self._shadow_root = None
        self.committed_epochs += 1
        return True, self.live_root, (time.perf_counter() - t0) * 1000.0

    def read_live_page(self, page_id: int) -> bytes:
        fname = self.live_page_files[int(page_id)]
        data = (self.extents_dir / fname).read_bytes()
        expected = self.live_page_hashes[int(page_id)]
        if _sha256_hex(data) != expected:
            raise ValueError(f"Merkle hash integrity failure on page {page_id}!")
        return data


class ObliqueNullspaceHolon:
    """Solis-style orthogonal nullspace associative memory via O(D^3) Woodbury push-through."""

    def __init__(self, dim: int = 128, ridge: float = 1e-4) -> None:
        self.dim = int(dim)
        self.ridge = float(ridge)
        self._keys: Dict[str, Tensor] = {}
        self._values: Dict[str, Tensor] = {}
        self._entities: Dict[str, str] = {}
        self._g_kk = torch.zeros((self.dim, self.dim), dtype=torch.float64)
        self._g_vk = torch.zeros((self.dim, self.dim), dtype=torch.float64)
        self._eye_d = torch.eye(self.dim, dtype=torch.float64)
        self._matrix = torch.zeros((self.dim, self.dim), dtype=torch.float32)

    def _solve_from_stats(self) -> None:
        if not self._keys:
            self._g_kk.zero_()
            self._g_vk.zero_()
            self._matrix.zero_()
            return
        lhs = self._g_kk + self.ridge * self._eye_d
        # Solve (K K^T + lambda I_D) W^T = K V^T -> W = (V K^T)(K K^T + lambda I_D)^-1
        w64 = torch.linalg.solve(lhs, self._g_vk.T).T
        self._matrix = w64.to(dtype=torch.float32)

    def write_verified_episode(
        self,
        episode_id: str,
        key: Tensor,
        value: Tensor,
        *,
        source_tag: str = "VERIFIED",
        entity_id: Optional[str] = None,
    ) -> None:
        if source_tag != "VERIFIED":
            raise PermissionError(f"Blocked unverified write with source_tag={source_tag!r}.")
        raw_k = key.detach().float().reshape(self.dim)
        k_norm = float(raw_k.norm().item())
        if k_norm < 1e-6:
            raise ValueError("Cannot store episode with zero-norm key.")
        k = raw_k / k_norm
        v = value.detach().float().reshape(self.dim)
        if episode_id in self._keys:
            old_k = self._keys[episode_id].to(dtype=torch.float64)
            old_v = self._values[episode_id].to(dtype=torch.float64)
            self._g_kk.sub_(torch.outer(old_k, old_k))
            self._g_vk.sub_(torch.outer(old_v, old_k))
        self._keys[episode_id] = k
        self._values[episode_id] = v
        k64 = k.to(dtype=torch.float64)
        v64 = v.to(dtype=torch.float64)
        self._g_kk.add_(torch.outer(k64, k64))
        self._g_vk.add_(torch.outer(v64, k64))
        if entity_id is not None:
            self._entities[episode_id] = entity_id
        else:
            self._entities.pop(episode_id, None)
        self._solve_from_stats()

    def _rebuild_exact(self) -> None:
        if not self._keys:
            self._g_kk.zero_()
            self._g_vk.zero_()
            self._matrix.zero_()
            return
        ids = list(self._keys.keys())
        k_mat = torch.stack([self._keys[i] for i in ids], dim=1).to(dtype=torch.float64)  # (D, M)
        v_mat = torch.stack([self._values[i] for i in ids], dim=1).to(dtype=torch.float64)  # (D, M)
        self._g_kk = k_mat @ k_mat.T
        self._g_vk = v_mat @ k_mat.T
        self._solve_from_stats()

    def retrieve(self, key: Tensor) -> Tensor:
        raw_k = key.detach().float().reshape(self.dim)
        k_norm = float(raw_k.norm().item())
        if k_norm < 1e-6:
            return torch.zeros((self.dim,), dtype=torch.float32)
        return self._matrix @ (raw_k / k_norm)

    def forget_episode(self, episode_id: str) -> bool:
        if episode_id not in self._keys:
            return False
        self._keys.pop(episode_id, None)
        self._values.pop(episode_id, None)
        self._entities.pop(episode_id, None)
        self._rebuild_exact()
        return True

    def forget_entity(self, entity_id: str) -> int:
        targets = [eid for eid, owner in self._entities.items() if owner == entity_id]
        if not targets:
            return 0
        for eid in targets:
            self._keys.pop(eid, None)
            self._values.pop(eid, None)
            self._entities.pop(eid, None)
        self._rebuild_exact()
        return len(targets)


@dataclass
class EntityFile:
    entity_id: str
    id_vec: Tensor
    voice_vec: Tensor
    face_vec: Tensor
    bond_score: float = 0.0
    last_seen_day: float = 0.0
    last_bond_consolidation_day: float = -1e9
    interaction_count: int = 0
    perspective_notes: List[str] = field(default_factory=list)

    @property
    def is_pnn_crystallized(self) -> bool:
        return self.bond_score >= 5.0


class EntityHolonRegistry:
    """Persistent pSTS/ATL/FFA face+voice EntityID holons with spaced multi-year bond retention."""

    def __init__(
        self,
        dim: int = 128,
        spec: Optional[EntityBondPersistenceSpec] = None,
        *,
        min_similarity_threshold: float = 0.55,
        min_bond_spacing_days: float = 0.25,  # 6 h spaced consolidation prevents 0.25 s PNN spam
    ) -> None:
        self.dim = int(dim)
        self.spec = spec or EntityBondPersistenceSpec()
        self.min_similarity_threshold = float(min_similarity_threshold)
        self.min_bond_spacing_days = float(min_bond_spacing_days)
        self.entities: Dict[str, EntityFile] = {}

    def _unit(self, x: Tensor) -> Optional[Tensor]:
        v = x.detach().float().reshape(self.dim)
        n = float(v.norm().item())
        if n < 1e-6:
            return None
        return v / n

    def upsert_entity(
        self,
        entity_id: str,
        *,
        voice_cue: Optional[Tensor] = None,
        face_cue: Optional[Tensor] = None,
        day: float = 0.0,
        bond_delta: float = 0.5,
        force_consolidation: bool = False,
        perspective_note: Optional[str] = None,
    ) -> EntityFile:
        vn = self._unit(voice_cue) if voice_cue is not None else None
        fn = self._unit(face_cue) if face_cue is not None else None
        if entity_id not in self.entities:
            seed_bytes = hashlib.sha256(entity_id.encode("utf-8")).digest()
            seed_int = int.from_bytes(seed_bytes[:8], "little") % (2 ** 63 - 1)
            gen = torch.Generator().manual_seed(seed_int)
            id_v = self._unit(torch.randn(self.dim, generator=gen))
            assert id_v is not None
            ef = EntityFile(
                entity_id=entity_id,
                id_vec=id_v,
                voice_vec=vn if vn is not None else torch.zeros(self.dim),
                face_vec=fn if fn is not None else torch.zeros(self.dim),
                bond_score=max(0.0, float(bond_delta)),
                last_seen_day=float(day),
                last_bond_consolidation_day=float(day),
                interaction_count=1,
            )
            self.entities[entity_id] = ef
        else:
            ef = self.entities[entity_id]
            if vn is not None:
                u = self._unit(0.75 * ef.voice_vec + 0.25 * vn) if ef.voice_vec.norm() > 1e-6 else vn
                if u is not None:
                    ef.voice_vec = u
            if fn is not None:
                u = self._unit(0.75 * ef.face_vec + 0.25 * fn) if ef.face_vec.norm() > 1e-6 else fn
                if u is not None:
                    ef.face_vec = u
            # Gate bond increments by spaced multi-hour / NREM consolidation (prevents 10-frame spam)
            if force_consolidation or (float(day) - ef.last_bond_consolidation_day) >= self.min_bond_spacing_days:
                ef.bond_score += max(0.0, float(bond_delta))
                ef.last_bond_consolidation_day = float(day)
            ef.last_seen_day = max(ef.last_seen_day, float(day))
            ef.interaction_count += 1
        if perspective_note:
            ef.perspective_notes.append(perspective_note)
        return ef

    def identify(
        self,
        *,
        voice_cue: Optional[Tensor] = None,
        face_cue: Optional[Tensor] = None,
        current_day: float = 0.0,
        return_faded: bool = False,
    ) -> Optional[Tuple[str, float]]:
        """Recognize entity with open-set threshold rejection (ignores zero-norm cues)."""
        v_q = self._unit(voice_cue) if voice_cue is not None else None
        f_q = self._unit(face_cue) if face_cue is not None else None
        if v_q is None and f_q is None:
            return None

        best_id: Optional[str] = None
        best_score = -1.0
        for eid, ef in self.entities.items():
            elapsed = max(0.0, float(current_day) - ef.last_seen_day)
            ret = self.spec.retention_strength(elapsed, ef.bond_score)
            sims: List[float] = []
            if v_q is not None and float(ef.voice_vec.norm().item()) > 1e-6:
                sims.append(float((v_q * ef.voice_vec).sum().item()))
            if f_q is not None and float(ef.face_vec.norm().item()) > 1e-6:
                sims.append(float((f_q * ef.face_vec).sum().item()))
            if not sims:
                continue
            raw_sim = sum(sims) / len(sims)
            if not return_faded and raw_sim < self.min_similarity_threshold:
                continue
            score = raw_sim * ret
            if score > best_score:
                best_score = score
                best_id = eid
        if best_id is None:
            return None
        return best_id, best_score

    def forget_entity(self, entity_id: str) -> bool:
        return self.entities.pop(entity_id, None) is not None
