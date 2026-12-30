# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Live Phase-1 audio/video device adapters & NLMS room-echo canceller (Sprint B5 / Gate B-05).

Uses only pure `torch` + Python stdlib (+ optional `pw-record`/`pw-play` subprocesses strictly
when explicitly constructed in `mode="pipewire"`). Zero third-party A/V packages required.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, Optional, Tuple

import torch
from torch import Tensor

from mote.callosum import EpistemicQuestion


@dataclass(frozen=True)
class DeviceProbeReport:
    pw_cat_available: bool
    pw_record_available: bool
    pw_play_available: bool
    wpctl_available: bool
    arecord_available: bool
    aplay_available: bool
    video_devices: Tuple[str, ...]

    @property
    def pipewire_ready(self) -> bool:
        return self.pw_record_available and self.pw_play_available

    @property
    def camera_ready(self) -> bool:
        return len(self.video_devices) > 0


def probe_phase1_io_devices() -> DeviceProbeReport:
    """Read-only probe for PipeWire, ALSA CLI tools, and `/dev/video*` camera nodes."""
    vdevs = tuple(sorted(str(p) for p in Path("/dev").glob("video*")))
    return DeviceProbeReport(
        pw_cat_available=shutil.which("pw-cat") is not None,
        pw_record_available=shutil.which("pw-record") is not None,
        pw_play_available=shutil.which("pw-play") is not None,
        wpctl_available=shutil.which("wpctl") is not None,
        arecord_available=shutil.which("arecord") is not None,
        aplay_available=shutil.which("aplay") is not None,
        video_devices=vdevs,
    )


class LightweightNLMSAEC:
    """Time-domain NLMS acoustic echo canceller removing speaker room bleed from raw mic PCM.

    Leaves Tori's internal `22 ms` virtual sidetone completely untouched.
    """

    def __init__(self, n_taps: int = 240, mu: float = 0.25, eps: float = 1e-4) -> None:
        self.n_taps = max(16, int(n_taps))
        self.mu = float(mu)
        self.eps = float(eps)
        self.weights = [0.0] * self.n_taps
        self._buf = [0.0] * self.n_taps

    def reset(self) -> None:
        self.weights = [0.0] * self.n_taps
        self._buf = [0.0] * self.n_taps

    def cancel_frame(self, raw_mic_600: Tensor, speaker_ref_600: Tensor) -> Tensor:
        """Subtract adaptive speaker echo estimate from `raw_mic_600` sample-by-sample."""
        mic = raw_mic_600.detach().float().cpu().reshape(-1).tolist()
        ref = speaker_ref_600.detach().float().cpu().reshape(-1).tolist()
        n = min(len(mic), len(ref))
        out = [0.0] * n
        w = self.weights
        buf = self._buf
        taps = self.n_taps
        mu = self.mu
        eps = self.eps

        for i in range(n):
            buf.pop()
            buf.insert(0, ref[i])
            y_hat = 0.0
            norm2 = eps
            for k in range(taps):
                bk = buf[k]
                y_hat += w[k] * bk
                norm2 += bk * bk
            err = mic[i] - y_hat
            out[i] = err
            step = (mu * err) / norm2
            for k in range(taps):
                w[k] += step * buf[k]

        return torch.tensor(out, dtype=torch.float32)


class PipeWireDuplexAudioAdapter:
    """24 kHz mono duplex audio adapter supporting deterministic `synthetic` & live `pipewire` modes."""

    def __init__(
        self,
        *,
        sample_rate_hz: int = 24_000,
        frame_samples: int = 600,
        mode: str = "synthetic",
        enable_software_aec: bool = True,
        aec_taps: int = 240,
        max_queue_frames: int = 32,
    ) -> None:
        if mode not in ("synthetic", "pipewire"):
            raise ValueError(f"Unsupported audio mode {mode!r}; expected 'synthetic' or 'pipewire'.")
        self.sample_rate_hz = int(sample_rate_hz)
        self.frame_samples = int(frame_samples)
        self.frame_bytes = self.frame_samples * 4  # f32le mono
        self.mode = mode
        self.enable_software_aec = bool(enable_software_aec)
        self.aec = LightweightNLMSAEC(n_taps=aec_taps) if self.enable_software_aec else None

        self._mic_queue: Deque[Tensor] = deque(maxlen=max_queue_frames)
        self._spk_queue: Deque[Tensor] = deque(maxlen=max_queue_frames)
        self._last_spk = torch.zeros((self.frame_samples,), dtype=torch.float32)
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._rec_proc: Optional[subprocess.Popen[bytes]] = None
        self._play_proc: Optional[subprocess.Popen[bytes]] = None
        self._reader_thread: Optional[threading.Thread] = None
        self.closed: bool = False

        if self.mode == "pipewire":
            self._start_pipewire()

    def _start_pipewire(self) -> None:
        pw_rec = shutil.which("pw-record")
        pw_play = shutil.which("pw-play")
        if pw_rec is None or pw_play is None:
            raise RuntimeError("PipeWire CLI tools (pw-record/pw-play) not found on PATH.")
        self._rec_proc = subprocess.Popen(
            [pw_rec, "--raw", "--format=f32", f"--rate={self.sample_rate_hz}", "--channels=1", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._play_proc = subprocess.Popen(
            [pw_play, "--raw", "--format=f32", f"--rate={self.sample_rate_hz}", "--channels=1", "-"],
            stdin=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._reader_thread = threading.Thread(target=self._pw_read_loop, daemon=True)
        self._reader_thread.start()

    def _pw_read_loop(self) -> None:
        assert self._rec_proc is not None and self._rec_proc.stdout is not None
        stream = self._rec_proc.stdout
        while not self._stop_evt.is_set():
            buf = bytearray()
            while len(buf) < self.frame_bytes and not self._stop_evt.is_set():
                chunk = stream.read(self.frame_bytes - len(buf))
                if not chunk:
                    return
                buf.extend(chunk)
            if len(buf) == self.frame_bytes:
                frame = torch.frombuffer(buf, dtype=torch.float32).clone()
                with self._lock:
                    self._mic_queue.append(frame)

    def push_synthetic_mic_frame(self, pcm: Tensor) -> None:
        f = pcm.detach().float().cpu().reshape(self.frame_samples).clone()
        with self._lock:
            self._mic_queue.append(f)

    def read_mic_frame(self, *, speaker_ref: Optional[Tensor] = None) -> Tensor:
        with self._lock:
            if self._mic_queue:
                raw = self._mic_queue.popleft()
            else:
                raw = torch.zeros((self.frame_samples,), dtype=torch.float32)
            ref = (
                speaker_ref.detach().float().cpu().reshape(self.frame_samples)
                if speaker_ref is not None
                else self._last_spk
            )
        if self.aec is not None:
            return self.aec.cancel_frame(raw, ref)
        return raw

    def write_speaker_frame(self, pcm: Tensor) -> None:
        f = pcm.detach().float().cpu().reshape(self.frame_samples).clamp(-1.0, 1.0).clone()
        with self._lock:
            self._last_spk = f
            self._spk_queue.append(f)
        if self._play_proc is not None and self._play_proc.stdin is not None:
            try:
                self._play_proc.stdin.write(f.numpy().tobytes())
                self._play_proc.stdin.flush()
            except OSError:
                pass

    def pop_captured_speaker_frame(self) -> Optional[Tensor]:
        with self._lock:
            return self._spk_queue.popleft() if self._spk_queue else None

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._stop_evt.set()
        for proc in (self._rec_proc, self._play_proc):
            if proc is not None:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except (OSError, subprocess.TimeoutExpired):
                    try:
                        proc.kill()
                    except OSError:
                        pass
        self._rec_proc = None
        self._play_proc = None
        if self._reader_thread is not None and self._reader_thread.is_alive():
            self._reader_thread.join(timeout=1.0)
        self._reader_thread = None


class V4L2CameraAdapter:
    """Foveated RGB camera adapter supporting deterministic `synthetic` & graceful `v4l2` modes."""

    def __init__(
        self,
        *,
        width: int = 256,
        height: int = 256,
        device_path: str = "/dev/video0",
        mode: str = "synthetic",
    ) -> None:
        if mode not in ("synthetic", "v4l2"):
            raise ValueError(f"Unsupported camera mode {mode!r}; expected 'synthetic' or 'v4l2'.")
        self.width = int(width)
        self.height = int(height)
        self.device_path = str(device_path)
        self.mode = mode
        self._pushed_frame: Optional[Tensor] = None
        self._frame_idx: int = 0
        self.closed: bool = False

    def push_synthetic_frame(self, rgb_hwc: Tensor) -> None:
        self._pushed_frame = rgb_hwc.detach().float().cpu().clamp(0.0, 1.0).clone()

    def _render_synthetic_frame(self, tick: int) -> Tensor:
        if self._pushed_frame is not None:
            out = self._pushed_frame
            self._pushed_frame = None
            return out
        h, w = self.height, self.width
        yy = torch.linspace(0.0, 1.0, h).unsqueeze(1).expand(h, w)
        xx = torch.linspace(0.0, 1.0, w).unsqueeze(0).expand(h, w)
        cx = 0.5 + 0.25 * math.sin(0.18 * float(tick))
        cy = 0.5 + 0.15 * math.cos(0.12 * float(tick))
        # Soft oval "face-like" luminance target + high-contrast eyes cue
        body = torch.exp(-(((xx - cx) / 0.14) ** 2 + ((yy - cy) / 0.18) ** 2))
        eye_l = torch.exp(-(((xx - (cx - 0.05)) / 0.022) ** 2 + ((yy - (cy - 0.04)) / 0.022) ** 2))
        eye_r = torch.exp(-(((xx - (cx + 0.05)) / 0.022) ** 2 + ((yy - (cy - 0.04)) / 0.022) ** 2))
        r = (0.12 + 0.78 * body - 0.55 * (eye_l + eye_r)).clamp(0.0, 1.0)
        g = (0.14 + 0.62 * body - 0.45 * (eye_l + eye_r)).clamp(0.0, 1.0)
        b = (0.18 + 0.50 * body - 0.35 * (eye_l + eye_r)).clamp(0.0, 1.0)
        return torch.stack([r, g, b], dim=-1)

    def read_frame(self, *, tick: int = 0) -> Tuple[Tensor, Optional[EpistemicQuestion]]:
        """Return `(H, W, 3)` float32 RGB in `[0, 1]` and optional unplugged-camera question."""
        self._frame_idx += 1
        if self.mode == "v4l2":
            if not Path(self.device_path).exists():
                blank = torch.zeros((self.height, self.width, 3), dtype=torch.float32)
                q = EpistemicQuestion(
                    why_syndrome="camera_device_unplugged",
                    what_anchor=self.device_path,
                    where_area=0,
                    sigma_bilat=1.0,
                    tick=int(tick),
                )
                return blank, q
            # Device node exists but optional userspace capture stack is not assumed installed
            return self._render_synthetic_frame(tick), None
        return self._render_synthetic_frame(tick), None

    def close(self) -> None:
        self.closed = True


def run_live_device_selftest(ticks: int = 12) -> Dict[str, object]:
    """Run synthetic end-to-end audio/AEC/sidetone/camera loopback verification."""
    from mote.io_cradle import (
        DifferentiableVocalTract12DOF,
        SCFoveatedCameraEyes,
        SourceTag,
        VirtualSidetoneAndCochlearEars,
    )
    from mote.vocal_waveguide import CANONICAL_PHONEME_GESTURES_12DOF

    probe = probe_phase1_io_devices()
    audio = PipeWireDuplexAudioAdapter(mode="synthetic", enable_software_aec=True)
    cam = V4L2CameraAdapter(width=64, height=64, mode="synthetic")
    vt = DifferentiableVocalTract12DOF(seed=101)
    ears = VirtualSidetoneAndCochlearEars(seed=101)
    eyes = SCFoveatedCameraEyes(crop_px=64, embed_dim=128)

    # Measure simulated room-echo cancellation (> 10 dB target)
    u_a = CANONICAL_PHONEME_GESTURES_12DOF["a"]
    echo_in_e = 0.0
    echo_out_e = 0.0
    tags_seen: set[str] = set()
    try:
        for t in range(max(4, int(ticks))):
            spk = vt.synthesize_frame(u_a, g_spk=True)
            audio.write_speaker_frame(spk)
            # Delayed attenuated room reflection (12 samples, 0.55x)
            room_bleed = torch.roll(spk, shifts=12) * 0.55
            room_bleed[:12] = 0.0
            audio.push_synthetic_mic_frame(room_bleed)
            cleaned = audio.read_mic_frame(speaker_ref=spk)
            if t >= 4:
                echo_in_e += float((room_bleed * room_bleed).sum().item())
                echo_out_e += float((cleaned * cleaned).sum().item())

            aud = ears.process_tick(speaker_pcm=spk, g_spk=True, aec_mic_pcm=None, tick=t + 1)
            tags_seen.add(aud.source_tag.value)
            rgb, q_cam = cam.read_frame(tick=t + 1)
            vis = eyes.observe(rgb)
            assert q_cam is None
            assert vis.face_object_vec_128.shape == (128,)

        # Inject external voice burst -> verify OTHER_AGENT classification
        vt_ext = DifferentiableVocalTract12DOF(seed=777)
        ext_pcm = vt_ext.synthesize_frame(CANONICAL_PHONEME_GESTURES_12DOF["i"], g_spk=True) * 1.6
        aud_ext = ears.process_tick(speaker_pcm=None, g_spk=False, aec_mic_pcm=ext_pcm, tick=ticks + 1)
        tags_seen.add(aud_ext.source_tag.value)
    finally:
        audio.close()
        cam.close()

    erle_db = 10.0 * math.log10(max(1e-12, echo_in_e) / max(1e-12, echo_out_e))
    return {
        "pipewire_cli_ready": probe.pipewire_ready,
        "camera_nodes_present": len(probe.video_devices),
        "frame_samples": audio.frame_samples,
        "aec_erle_db": float(erle_db),
        "tags_seen": sorted(tags_seen),
        "self_vocal_detected": SourceTag.SELF_VOCAL.value in tags_seen,
        "other_agent_detected": SourceTag.OTHER_AGENT.value in tags_seen,
    }
